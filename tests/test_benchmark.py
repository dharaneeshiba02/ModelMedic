"""Tests for Group G1 powered end-to-end benchmark (`benchmark/runner.py`)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from modelmedic.benchmark import run_benchmark_grid
from modelmedic.benchmark.formatting import format_rate_percent
from modelmedic.chooser.grid import build_outcome_grid
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import VaultAccess
from modelmedic.types import SplitName


def _tiny_bench_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        data_dir=tmp_path / "bench_data",
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns').as_posix()}",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
        repair_isolation="inproc",
        chooser_grid_size="small",
        chooser_grid_rows=250,
        chooser_max_attempts=2,
        verifier_bootstrap_resamples=25,
        detector_min_group_size=10,
        detector_subgroup_bootstrap_resamples=30,
        detector_subgroup_max_resamples=200,
        detector_noise_k_folds=2,
        detector_shap_max_rows=50,
        detector_perm_max_rows=50,
        detector_perm_repeats=2,
    )


@pytest.fixture(scope="module")
def tiny_offline_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("bench_tiny_off")
    settings = _tiny_bench_settings(root)
    off_pq = root / "off_tiny.parquet"
    from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry

    fast_reg = RepairRegistry()
    for rname in ("group_balance", "downweight_noise"):
        fast_reg.register(DEFAULT_REGISTRY.get(rname))

    build_outcome_grid(
        out_parquet_path=off_pq,
        work_dir=root / "off_w",
        app_settings=settings,
        grid_size="small",
        scenario_slice=(0, 2),
        registry=fast_reg,
        seed=42,
        verbose=False,
    )
    return off_pq, root


def test_benchmark_tiny_e2e_resume_ablation_and_vault_audit(
    tiny_offline_bundle: tuple[Path, Path], tmp_path: Path
) -> None:
    """Fast tiny-scale E2E benchmark: ablation (0.0 & 0.01), resume, and <=1 vault read per run."""
    off_pq, _ = tiny_offline_bundle
    settings = _tiny_bench_settings(tmp_path)
    out_pq = tmp_path / "data" / "bench_tiny.parquet"
    work_dir = tmp_path / "bench_work"

    from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry

    fast_reg = RepairRegistry()
    for rname in ("group_balance", "downweight_noise"):
        fast_reg.register(DEFAULT_REGISTRY.get(rname))

    summary = run_benchmark_grid(
        out_parquet_path=out_pq,
        work_dir=work_dir,
        offline_grid_path=off_pq,
        app_settings=settings,
        mode="tiny",
        datasets=("synth_binary_subpop",),
        families=("logreg",),
        quota_per_cell=1,
        clean_quota=1,
        max_seed_tries=1,
        n_rows=300,
        scenario_slice=(0, 2),
        ablation_min_expected_gains=(0.0, 0.01),
        registry=fast_reg,
        seed=42,
        verbose=False,
    )

    assert out_pq.exists()
    assert summary.summary_json_path.exists()
    df = summary.results_df
    assert df.height > 0
    policies = set(df["policy"].to_list())
    assert {"smart", "smart@0.01", "fixed_playbook", "random", "try_everything", "do_nothing"} <= policies
    assert summary.overall_table
    assert summary.by_family_table
    assert summary.by_model_table
    assert summary.paired_diffs
    sum_json = json.loads(summary.summary_json_path.read_text(encoding="utf-8"))
    assert "effective_settings" in sum_json
    assert sum_json["effective_settings"]["stop_patience"] == settings.stop_patience
    assert not any("url" in k or "key" in k or "password" in k for k in sum_json["effective_settings"])

    # do_nothing reference has 0 attempts and 0 gain
    dn = df.filter(pl.col("policy") == "do_nothing")
    assert all(float(v) == 0.0 for v in dn["final_gain"].to_list())
    assert all(int(v) == 0 for v in dn["attempts_count"].to_list())

    # Vault audit: at most 1 read per run_id, and 0 for do_nothing
    ledger = VaultAccess(ledger_path=work_dir / "vault_ledger.db")
    counts_by_run = Counter(entry.run_id for entry in ledger.audit_log)
    for row in df.to_dicts():
        rid = str(row["run_id"])
        if row["policy"] == "do_nothing":
            assert counts_by_run.get(rid, 0) == 0
        else:
            assert counts_by_run.get(rid, 0) <= 1

    # Resume check: drop last row from Parquet/JSONL and re-run -> identical shape & values
    partial = df.head(max(1, df.height - 1))
    partial.write_parquet(out_pq)
    out_pq.with_suffix(".jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in partial.to_dicts()) + "\n",
        encoding="utf-8",
    )
    resumed = run_benchmark_grid(
        out_parquet_path=out_pq,
        work_dir=work_dir,
        offline_grid_path=off_pq,
        app_settings=settings,
        mode="tiny",
        datasets=("synth_binary_subpop",),
        families=("logreg",),
        quota_per_cell=1,
        clean_quota=1,
        max_seed_tries=1,
        n_rows=300,
        scenario_slice=(0, 2),
        ablation_min_expected_gains=(0.0, 0.01),
        registry=fast_reg,
        seed=42,
        verbose=False,
    )
    assert resumed.results_df.shape == df.shape


def test_benchmark_test_split_never_feeds_back(
    tiny_offline_bundle: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assert TEST split is never read during chooser training or pipeline decisions (reporting only)."""
    import modelmedic.benchmark.runner as bench_mod

    off_pq, _ = tiny_offline_bundle
    settings = _tiny_bench_settings(tmp_path)
    out_pq = tmp_path / "data" / "bench_test_guard.parquet"
    work_dir = tmp_path / "bench_work_tg"

    from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry

    fast_reg = RepairRegistry()
    for rname in ("group_balance", "downweight_noise"):
        fast_reg.register(DEFAULT_REGISTRY.get(rname))

    events: list[str] = []
    orig_pipeline = bench_mod.run_repair_pipeline
    orig_eval_test = bench_mod._evaluate_test_reporting_only
    orig_load_lazy = bench_mod.load_split_lazy

    def guarded_load_lazy(manifest: Any, split: SplitName, *args: Any, **kwargs: Any) -> Any:
        if split == SplitName.TEST:
            events.append("read_test")
        return orig_load_lazy(manifest, split, *args, **kwargs)

    def guarded_pipeline(*args: Any, **kwargs: Any) -> Any:
        events.append("pipeline_start")
        res = orig_pipeline(*args, **kwargs)
        events.append("pipeline_end")
        return res

    def guarded_eval_test(*args: Any, **kwargs: Any) -> tuple[float, float]:
        events.append("report_test_start")
        out = orig_eval_test(*args, **kwargs)
        events.append("report_test_end")
        return out

    monkeypatch.setattr(bench_mod, "load_split_lazy", guarded_load_lazy)
    monkeypatch.setattr(bench_mod, "run_repair_pipeline", guarded_pipeline)
    monkeypatch.setattr(bench_mod, "_evaluate_test_reporting_only", guarded_eval_test)

    run_benchmark_grid(
        out_parquet_path=out_pq,
        work_dir=work_dir,
        offline_grid_path=off_pq,
        app_settings=settings,
        mode="tiny",
        datasets=("synth_binary_subpop",),
        families=("logreg",),
        quota_per_cell=1,
        clean_quota=0,
        max_seed_tries=2,
        n_rows=350,
        scenario_slice=(0, 1),
        ablation_min_expected_gains=(0.0,),
        registry=fast_reg,
        seed=42,
        verbose=False,
    )

    # Every "read_test" event must occur strictly between "report_test_start" and "report_test_end"
    in_pipeline = False
    in_report = False
    for ev in events:
        if ev == "pipeline_start":
            in_pipeline = True
        elif ev == "pipeline_end":
            in_pipeline = False
        elif ev == "report_test_start":
            in_report = True
        elif ev == "report_test_end":
            in_report = False
        elif ev == "read_test":
            assert not in_pipeline, "TEST split was read inside run_repair_pipeline!"
            assert in_report, "TEST split was read outside _evaluate_test_reporting_only!"


def test_benchmark_no_resume_resets_scoped_vault_ledger(
    tiny_offline_bundle: tuple[Path, Path], tmp_path: Path
) -> None:
    """A fresh run may change repair settings without inheriting old candidate bindings."""
    from modelmedic.pipeline.run_loop import clear_pipeline_cache
    from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry

    off_pq, _ = tiny_offline_bundle
    settings = _tiny_bench_settings(tmp_path).model_copy(update={"n_jobs": 1})
    out_pq = tmp_path / "data" / "bench_no_resume.parquet"
    work_dir = tmp_path / "bench_no_resume_work"
    fast_reg = RepairRegistry()
    for rname in ("group_balance", "downweight_noise"):
        fast_reg.register(DEFAULT_REGISTRY.get(rname))

    kwargs: dict[str, Any] = {
        "out_parquet_path": out_pq,
        "work_dir": work_dir,
        "offline_grid_path": off_pq,
        "mode": "tiny",
        "datasets": ("synth_binary_subpop",),
        "families": ("logreg",),
        "quota_per_cell": 1,
        "clean_quota": 1,
        "max_seed_tries": 1,
        "n_rows": 300,
        "scenario_slice": (0, 1),
        "ablation_min_expected_gains": (0.0,),
        "registry": fast_reg,
        "seed": 42,
        "verbose": False,
        "resume": False,
    }
    first = run_benchmark_grid(app_settings=settings, **kwargs)
    first_run_id = str(
        first.results_df.filter(pl.col("policy") != "do_nothing")["run_id"][0]
    )
    stale_ledger = VaultAccess(ledger_path=work_dir / "vault_ledger.db")
    stale_ledger.authorize_read(first_run_id, purpose="stale_test_entry")
    clear_pipeline_cache()
    second = run_benchmark_grid(
        app_settings=settings.model_copy(update={"n_jobs": 2}), **kwargs
    )

    assert first.results_df.height == second.results_df.height
    assert not any(
        any(
            message in str(reason)
            for message in (
                "different candidate was already verified",
                "VAULT already read",
            )
        )
        for reason in second.results_df["stop_reason"].to_list()
    )


@pytest.mark.slow
def test_benchmark_medium_slow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Powered medium benchmark at 20k rows (synth_credit_tabular at natural 1,400 rows) in tmp_path."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    settings = AppSettings(
        data_dir=data_dir,
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns').as_posix()}",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
        repair_isolation="inproc",
        chooser_grid_rows=20_000,
        chooser_max_attempts=3,
        verifier_bootstrap_resamples=100,
    )
    summary = run_benchmark_grid(
        out_parquet_path=data_dir / "benchmarks" / "benchmark_runs_medium.parquet",
        work_dir=tmp_path / ".work_medium",
        offline_grid_path=None,
        mode="medium",
        app_settings=settings,
        ablation_min_expected_gains=(0.0, 0.01),
        seed=42,
        verbose=True,
    )
    assert summary.results_df.height > 0


@pytest.mark.slow
def test_benchmark_full_slow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full benchmark run across all quotas and 20k-row datasets in tmp_path."""
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    settings = AppSettings(
        data_dir=data_dir,
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns').as_posix()}",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
        repair_isolation="inproc",
        chooser_grid_rows=20_000,
        chooser_max_attempts=3,
    )
    summary = run_benchmark_grid(
        out_parquet_path=data_dir / "benchmarks" / "benchmark_runs_full.parquet",
        work_dir=tmp_path / ".work_full",
        offline_grid_path=None,
        mode="full",
        app_settings=settings,
        ablation_min_expected_gains=(0.0, 0.01),
        seed=42,
        verbose=True,
    )
    assert summary.results_df.height > 0


def test_g2_report_export_synthetic_and_no_matplotlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build report from tiny synthetic table (with & without matplotlib) with zero secrets/vault rows."""
    from modelmedic.benchmark import export_benchmark_report

    synth_df = pl.DataFrame(
        [
            {
                "scenario_id": f"sc_{i}",
                "dataset_name": "synth_binary_subpop",
                "model_family": "logreg",
                "failure_family": "clean" if i == 0 else "shift",
                "failure_mode": "clean" if i == 0 else "data_shift_tilt",
                "severity": 0.0 if i == 0 else 0.55,
                "seed": 42 + i,
                "materialized": i > 0,
                "materialized_drop": 0.0 if i == 0 else 0.08,
                "policy": pol,
                "chooser_min_expected_gain": 0.0,
                "run_id": f"r_{i}_{pol}",
                "final_status": "no_failure_detected" if i == 0 else "accepted_awaiting_approval",
                "accepted": i > 0 and pol in ("smart", "fixed_playbook"),
                "verifier_gain": 0.05 if (i > 0 and pol in ("smart", "fixed_playbook")) else 0.0,
                "verifier_harm": 0.0,
                "final_gain": 0.05 if (i > 0 and pol in ("smart", "fixed_playbook")) else 0.0,
                "attempts_count": 0 if i == 0 else 1,
                "attempts_json": "[]",
                "time_sec": 0.5,
                "stop_reason": "ok",
                "test_overall_gain": 0.04 if (i > 0 and pol in ("smart", "fixed_playbook")) else 0.0,
                "test_weak_group_gain": 0.04 if (i > 0 and pol in ("smart", "fixed_playbook")) else 0.0,
                "test_targeted_gain": 0.04 if (i > 0 and pol in ("smart", "fixed_playbook")) else 0.0,
                "model_well_specified": False,
            }
            for i in range(3)
            for pol in ("smart", "fixed_playbook", "random", "do_nothing")
        ]
    )

    # 1. With matplotlib disabled -> skips charts cleanly
    monkeypatch.setattr("modelmedic.benchmark.report._try_import_matplotlib", lambda: None)
    res_no_mpl = export_benchmark_report(
        benchmark_df=synth_df,
        scaling_parquet_path=tmp_path / "missing_scale.parquet",
        markdown_path=tmp_path / "rep_nompl.md",
        data_export_dir=tmp_path / "exp_nompl",
        charts_dir=tmp_path / "charts_nompl",
        bootstrap_resamples=30,
    )
    assert res_no_mpl.markdown_path.exists()
    assert res_no_mpl.charts_generated == ()
    assert res_no_mpl.scaling_included is False
    md_text = res_no_mpl.markdown_path.read_text(encoding="utf-8")
    assert "Where It Did Not Work" in md_text
    assert "Scaling curves skipped" in md_text
    assert "mysql+pymysql://" not in md_text
    assert "vault_row_ids" not in md_text
    assert (tmp_path / "exp_nompl" / "g1_overall.csv").exists()


def test_g2_scaling_benchmark_tiny_sizes_and_resume(tmp_path: Path) -> None:
    """Run scaling benchmark at two tiny sizes with warm-up excluded, 3 repeats, caps, and resume."""
    import json

    from modelmedic.benchmark import export_benchmark_report, run_scaling_benchmark

    settings = _tiny_bench_settings(tmp_path).model_copy(
        update={"repair_threshold_min_val_rows": 10}
    )
    out_pq = tmp_path / "bench" / "scaling_tiny.parquet"
    res = run_scaling_benchmark(
        sizes=(200, 350),
        repeats=3,
        warmup=True,
        out_parquet_path=out_pq,
        work_dir=tmp_path / "scale_work",
        app_settings=settings,
        seed=42,
        verbose=False,
    )
    assert out_pq.exists()
    assert res.results_df.height == 20  # 10 stages x 2 sizes (warm-up excluded)
    assert res.warmup_excluded is True
    assert res.repeats == 3
    assert set(res.results_df["n_rows"].to_list()) == {200, 350}
    for row in res.results_df.to_dicts():
        assert row["repeats"] == 3
        assert row["wall_min_sec"] <= row["wall_median_sec"] <= row["wall_max_sec"]
        reps = json.loads(row["wall_repeats_sec"])
        assert len(reps) == 3

    assert res.summary_json_path.exists()
    summary_data = json.loads(res.summary_json_path.read_text(encoding="utf-8"))
    assert summary_data["warmup_excluded"] is True
    assert summary_data["repeats"] == 3
    assert summary_data["includes_1m"] is False
    assert "cpu" in summary_data["machine_info"]
    assert "ram_total_gb" in summary_data["machine_info"]
    assert "run_appeared_idle" in summary_data["machine_info"]
    assert len(summary_data["stage_caps"]) >= 6

    rep_res = export_benchmark_report(
        benchmark_parquet_path=None,
        scaling_parquet_path=out_pq,
        markdown_path=tmp_path / "scale_rep.md",
        data_export_dir=tmp_path / "scale_exp",
        charts_dir=tmp_path / "scale_charts",
    )
    rep_md = rep_res.markdown_path.read_text(encoding="utf-8")
    assert "Several stages are capped, so this does not show how the system scales beyond 100k." in rep_md
    assert "Row & Sample Caps per Stage" in rep_md
    assert "Log-log slopes" not in rep_md

    # Resume check
    res2 = run_scaling_benchmark(
        sizes=(200, 350),
        repeats=3,
        warmup=True,
        out_parquet_path=out_pq,
        work_dir=tmp_path / "scale_work",
        app_settings=settings,
        resume=True,
        seed=42,
        verbose=False,
    )
    assert res2.results_df.shape == res.results_df.shape


def test_g2_benchmark_run_results_sqlite_migration_and_roundtrip(tmp_path: Path) -> None:
    """Verify Alembic single head, benchmark_run_results table on SQLite, and idempotent CRUD."""
    from alembic.script import ScriptDirectory
    from sqlalchemy.orm import Session

    from alembic import command
    from modelmedic.db.engine import build_alembic_config, get_engine
    from modelmedic.db.repository import Repository

    db_url = f"sqlite:///{(tmp_path / 'bench_db.db').as_posix()}"
    cfg = build_alembic_config(db_url)
    heads = ScriptDirectory.from_config(cfg).get_heads()
    assert len(heads) == 1
    command.upgrade(cfg, "head")
    eng = get_engine(db_url=db_url)

    sample_rows = [
        {
            "scenario_id": "sc_sqlite_1",
            "failure_family": "noise",
            "model_family": "logreg",
            "dataset_name": "synth_binary_subpop",
            "policy": "smart",
            "final_status": "accepted_awaiting_approval",
            "accepted": True,
            "verifier_gain": 0.04,
            "verifier_harm": 0.0,
            "final_gain": 0.04,
            "test_overall_gain": 0.03,
            "test_weak_group_gain": 0.03,
            "attempts_count": 1,
            "time_sec": 1.2,
        }
    ]
    with Session(eng) as session:
        repo = Repository(session)
        n1 = repo.save_benchmark_run_results(benchmark_id="g1_test", rows=sample_rows)
        n2 = repo.save_benchmark_run_results(benchmark_id="g1_test", rows=sample_rows)
        session.commit()
        assert n1 == 1
        assert n2 == 0
        loaded = repo.list_benchmark_run_results(benchmark_id="g1_test")
        assert len(loaded) == 1
        assert loaded[0].accepted is True
        assert loaded[0].final_gain == 0.04
    eng.dispose()


def test_g2b_candidate_predictions_differ_and_yield_nonzero_test_gain(tmp_path: Path) -> None:
    """Verify PipelineResult.best_candidate_adapter is excluded from JSON and yields non-zero TEST delta."""
    import numpy as np

    from modelmedic.benchmark.runner import _evaluate_test_reporting_only
    from modelmedic.chooser.grid import _fit_family_adapter, _make_grid_dataset
    from modelmedic.data.io import ROW_ID_COL
    from modelmedic.data.splits import load_split_lazy
    from modelmedic.injectors.subgroup_drop import inject_subgroup_underrepresented
    from modelmedic.pipeline import run_repair_pipeline
    from modelmedic.repairs.base import load_repair_splits
    from modelmedic.types import FailureType, SplitName

    settings = _tiny_bench_settings(tmp_path).model_copy(
        update={"chooser_policy": "fixed_playbook", "chooser_max_attempts": 1}
    )
    manifest, ds_settings = _make_grid_dataset(
        "synth_binary_subpop", 42, tmp_path / "ds", target_rows=800, fast_mode=True, ratios=settings.split_ratios
    )
    inj = inject_subgroup_underrepresented(
        manifest, ds_settings, severity=0.85, seed=42, out_dir=tmp_path / "inj"
    )
    ov = inj.split_parquet_overrides
    pub_ov = {k: v for k, v in ov.items() if k in (SplitName.TRAIN, SplitName.VALIDATION)}
    tr_df, _, _ = load_repair_splits(
        manifest, ds_settings, split_parquet_overrides=pub_ov, max_rows=50_000, seed=42
    )
    feat_cols = [c for c in tr_df.columns if c not in {ROW_ID_COL, ds_settings.target_column}]
    base = _fit_family_adapter(
        "logreg", tr_df[feat_cols], tr_df[ds_settings.target_column].to_numpy(), seed=42, n_jobs=1, fast_mode=True
    )
    res = run_repair_pipeline(
        base, manifest, ds_settings, run_id=9201, app_settings=settings, split_parquet_overrides=ov, seed=42
    )
    assert "best_candidate_adapter" not in res.model_dump()
    assert "best_candidate_adapter" not in res.model_dump_json()
    if res.submitted_candidate_id is not None:
        assert res.best_candidate_adapter is not None
        test_df = load_split_lazy(manifest, SplitName.TEST).sort(ROW_ID_COL).collect().to_pandas()
        b_pred = base.predict(test_df[feat_cols])
        c_pred = res.best_candidate_adapter.predict(test_df[feat_cols])
        assert int(np.sum(c_pred != b_pred)) > 0
        tg = next((f.affected_group for f in res.findings if f.failure_type == FailureType.SUBGROUP_DROP), None)
        ov_g, wk_g = _evaluate_test_reporting_only(
            base, res.best_candidate_adapter, manifest, ds_settings, ov, target_group=tg, n_bins=4
        )
        assert ov_g != 0.0 or wk_g != 0.0


def test_build_report_cli_parquet_flag_and_99_guard(tmp_path: Path) -> None:
    """Verify build_report --parquet fails loudly when missing, non-99, or missing G2b fields."""
    import polars as pl
    import pytest

    from modelmedic.benchmark import export_benchmark_report
    from scripts.build_report import main as build_report_main

    missing = tmp_path / "does_not_exist.parquet"
    with pytest.raises(FileNotFoundError, match="does_not_exist.parquet"):
        build_report_main(["--parquet", str(missing), "--no-readme"])

    bad_g2b = tmp_path / "bad_g2b.parquet"
    pl.DataFrame({"scenario_id": ["s1"], "policy": ["smart"]}).write_parquet(bad_g2b)
    with pytest.raises(ValueError, match="test_targeted_gain"):
        export_benchmark_report(
            benchmark_parquet_path=bad_g2b,
            scaling_parquet_path=None,
            markdown_path=tmp_path / "out.md",
            data_export_dir=tmp_path / "exports",
            charts_dir=tmp_path / "charts",
        )

    non_99 = tmp_path / "only_one_scenario.parquet"
    pl.DataFrame([
        {
            "scenario_id": "sc_1",
            "dataset_name": "synth_binary_subpop",
            "model_family": "logreg",
            "failure_family": "clean",
            "failure_mode": "clean",
            "severity": 0.0,
            "seed": 42,
            "materialized": False,
            "materialized_drop": 0.0,
            "model_well_specified": False,
            "policy": "smart",
            "chooser_min_expected_gain": 0.0,
            "run_id": "r_1",
            "final_status": "NO_FAILURE_DETECTED",
            "accepted": False,
            "verifier_gain": 0.0,
            "verifier_harm": 0.0,
            "final_gain": 0.0,
            "attempts_count": 0,
            "attempts_json": "[]",
            "time_sec": 0.1,
            "stop_reason": "No failure detected",
            "test_overall_gain": 0.0,
            "test_weak_group_gain": 0.0,
            "test_targeted_gain": 0.0,
        }
    ]).write_parquet(non_99)
    with pytest.raises(ValueError, match="Expected 99 benchmark scenarios, got 1"):
        build_report_main(["--parquet", str(non_99), "--no-readme"])


def test_build_pinned_benchmark_settings_ignores_ambient_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify benchmark settings pin ML/verifier/stop values regardless of env vars."""
    from modelmedic.benchmark import build_pinned_benchmark_settings, effective_settings_snapshot

    monkeypatch.setenv("STOP_PATIENCE", "9")
    monkeypatch.setenv("DETECTOR_MIN_GROUP_SIZE", "99")
    monkeypatch.setenv("VERIFIER_BOOTSTRAP_RESAMPLES", "25")

    s = build_pinned_benchmark_settings(data_dir=tmp_path / "data")
    assert s.stop_patience == 3
    assert s.detector_min_group_size == 30
    assert s.verifier_bootstrap_resamples == 100
    assert s.repair_isolation == "inproc"
    assert s.chooser_max_attempts == 3
    snap = effective_settings_snapshot(s, seed=42)
    assert snap["benchmark_seed"] == 42
    assert snap["stop_patience"] == 3
    assert snap["detector_min_group_size"] == 30


def test_synth_credit_10k_stratum_and_run_benchmark_seed_cli(tmp_path: Path) -> None:
    """Verify synth_credit_tabular_10k stays >=10k rows and run_benchmark CLI accepts --seed."""
    from modelmedic.chooser.grid import _make_grid_dataset
    from scripts.run_benchmark import _parse_args

    m_small, _ = _make_grid_dataset("synth_credit_tabular", 42, tmp_path / "ds_small", target_rows=12_000, fast_mode=False)
    m_10k, _ = _make_grid_dataset("synth_credit_tabular_10k", 42, tmp_path / "ds_10k", target_rows=10_000, fast_mode=False)
    assert sum(m_small.row_counts.values()) == 1400
    assert sum(m_10k.row_counts.values()) >= 10_000

    ns_def = _parse_args([])
    ns_s = _parse_args(["--seed", "101", "--size", "medium", "--include-10k"])
    assert ns_def.seed == 42
    assert ns_def.include_10k is False
    assert ns_s.seed == 101
    assert ns_s.size == "medium"
    assert ns_s.include_10k is True


def test_medium_scenario_ids_match_shiba_m2_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assert default medium benchmark selects the exact 99 Shiba-m2 scenario_ids without drift."""
    import json
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    import modelmedic.benchmark.runner as bench_mod
    from modelmedic.benchmark.runner import (
        _select_benchmark_scenarios,
        build_pinned_benchmark_settings,
    )
    from modelmedic.chooser.grid import _GRID_DATASETS, _GRID_FAMILIES

    fixture_path = Path("tests/fixtures/shiba_m2_medium_99_scenarios.json")
    expected_ids = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert len(expected_ids) == 99
    expected_set = set(expected_ids)

    dummy_m = SimpleNamespace(parquet_path=tmp_path / "dummy.parquet")
    dummy_s = SimpleNamespace(target_column="target", sensitive_columns=["group"])
    dummy_df = pd.DataFrame({"x0": [0.0, 1.0], "group": ["A", "B"], "target": [0, 1]})
    dummy_ad = SimpleNamespace(
        feature_names=["x0", "group"],
        classes_=np.array([0, 1]),
        predict_proba=lambda X: np.tile([0.4, 0.6], (len(X), 1)),
    )
    monkeypatch.setattr(bench_mod, "_make_grid_dataset", lambda *a, **kw: (dummy_m, dummy_s))
    monkeypatch.setattr(bench_mod, "load_repair_splits", lambda *a, **kw: (dummy_df, dummy_df, None))
    monkeypatch.setattr(bench_mod, "_fit_bench_adapter", lambda *a, **kw: dummy_ad)
    monkeypatch.setattr(bench_mod, "to_public_manifest", lambda m: m)
    monkeypatch.setattr(bench_mod, "detect_subgroup_drop", lambda *a, **kw: None)
    monkeypatch.setattr(bench_mod, "detect_noisy_labels", lambda *a, **kw: None)
    monkeypatch.setattr(bench_mod, "detect_data_shift", lambda *a, **kw: None)
    monkeypatch.setattr(bench_mod, "_split_validation_halves", lambda y, *a, **kw: (np.array([True, False]), np.array([False, True])))
    monkeypatch.setattr(bench_mod, "_prepare_binned_sensitive_maps", lambda *a, **kw: ({}, {}))

    last_sc_id = {"id": ""}

    def _fake_inj(
        manifest: Any,
        settings: Any,
        mode_name: str,
        sev: float,
        seed: int,
        out_dir: Path,
        ledger_dir: Path | None = None,
    ) -> dict[Any, Path]:
        last_sc_id["id"] = out_dir.name
        return {}

    monkeypatch.setattr(bench_mod, "_apply_scenario_injection", _fake_inj)

    monkeypatch.setattr(
        bench_mod,
        "_check_materialized_half_a",
        lambda *a, **kw: (last_sc_id["id"] in expected_set, 0.1 if last_sc_id["id"] in expected_set else 0.0),
    )

    settings = build_pinned_benchmark_settings(data_dir=tmp_path / "data")
    scenarios, _ = _select_benchmark_scenarios(
        datasets=_GRID_DATASETS,
        families=_GRID_FAMILIES,
        quota_per_cell=settings.benchmark_quota_per_cell,
        clean_quota=settings.benchmark_clean_quota,
        max_seed_tries=settings.benchmark_max_seed_tries,
        target_rows=settings.chooser_grid_rows,
        fast_mode=False,
        work_dir=tmp_path / "work",
        app_settings=settings,
        base_seed=42,
    )
    actual_ids = [str(sc["scenario_id"]) for sc in scenarios]
    assert len(actual_ids) == 99
    assert sorted(actual_ids) == sorted(expected_ids)


def test_accept_rate_format_uses_integer_counts_and_round_half_up() -> None:
    assert format_rate_percent(25, 99) == "25.3%"
    assert format_rate_percent(1, 8) == "12.5%"


def test_report_and_readme_consistency_from_fixture_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify every headline count in report + README block matches independent fixture sums."""
    import hashlib
    import json

    from modelmedic.benchmark import (
        export_benchmark_report,
        summarize_clean_false_alarms_by_spec,
        summarize_outcome_causes,
    )
    from modelmedic.benchmark.report import (
        BORDERLINE_VARIABILITY_CAVEAT,
        README_RESULTS_BEGIN,
        README_RESULTS_END,
    )

    monkeypatch.setattr("modelmedic.benchmark.report._try_import_matplotlib", lambda: None)

    policies = ("do_nothing", "fixed_playbook", "random", "smart", "try_everything")
    # 6 scenarios: 3 clean (2 well-specified [1 FA], 1 misspecified [1 FA]), 2 shift, 1 noise
    scenario_specs = [
        ("sc_c_ws_ok", "synth_binary_subpop", "hist_gbm", "clean", "clean", True, 0, False, "NO_FAILURE_DETECTED", "No failure", 0.0, 0.0),
        ("sc_c_ws_fa", "synth_credit_tabular", "random_forest", "clean", "clean", True, 2, False, "NO_SAFE_REPAIR_ORIGINAL_KEPT", "Below required margin and CI does not exclude zero", 0.002, 0.0),
        ("sc_c_ms_fa", "synth_binary_subpop", "logreg", "clean", "clean", False, 3, False, "NO_SAFE_REPAIR_ORIGINAL_KEPT", "Harm elsewhere exceeds tolerance", 0.015, 0.0),
        ("sc_shift_acc", "synth_binary_subpop", "logreg", "shift", "data_shift_tilt", False, 1, True, "ACCEPTED_AWAITING_APPROVAL", "ok", 0.085, 0.06),
        ("sc_shift_b4", "synth_multiclass_subpop", "xgboost", "shift", "mean_scale", True, 2, False, "NO_SAFE_REPAIR_ORIGINAL_KEPT", "Below required margin and harm elsewhere", -0.01, 0.0),
        ("sc_noise_b2b", "synth_credit_tabular", "lightgbm", "noise", "noisy_labels_uniform", True, 2, False, "NO_SAFE_REPAIR_ORIGINAL_KEPT", "CI does not exclude zero", 0.021, 0.0),
    ]
    rows = []
    for sc_id, ds, mod, fam, mode, ws, att, fp_acc, fp_stat, fp_reason, v_gain, t_gain in scenario_specs:
        for pol in policies:
            if pol == "do_nothing":
                acc, stat, reason, attempts, gain, tg = False, "no_repair_reference", "do_nothing", 0, 0.0, 0.0
            elif pol == "random":
                acc = False
                stat = "NO_FAILURE_DETECTED" if fam == "clean" and att == 0 else "NO_SAFE_REPAIR_ORIGINAL_KEPT"
                reason = "No failure" if fam == "clean" and att == 0 else "No candidate beat original on validation"
                attempts, gain, tg = att, 0.0, 0.0
            elif pol == "smart":
                acc = sc_id == "sc_shift_acc"
                stat = "ACCEPTED_AWAITING_APPROVAL" if acc else fp_stat
                reason = fp_reason
                attempts, gain, tg = att, (v_gain if acc else 0.0), (t_gain if acc else 0.0)
            else:
                acc = fp_acc
                stat, reason, attempts, gain, tg = fp_stat, fp_reason, att, (v_gain if acc else 0.0), (t_gain if acc else 0.0)
            rows.append({
                "scenario_id": sc_id,
                "dataset_name": ds,
                "model_family": mod,
                "failure_family": fam,
                "failure_mode": mode,
                "severity": 0.0 if fam == "clean" else 0.3,
                "seed": 77,
                "materialized": fam != "clean",
                "materialized_drop": 0.0 if fam == "clean" else 0.08,
                "model_well_specified": ws,
                "policy": pol,
                "chooser_min_expected_gain": 0.0,
                "run_id": f"{sc_id}__{pol}",
                "final_status": stat,
                "accepted": acc,
                "verifier_gain": v_gain if attempts > 0 else 0.0,
                "verifier_harm": 0.0,
                "final_gain": gain,
                "attempts_count": attempts,
                "attempts_json": "[]",
                "time_sec": 0.25 if attempts else 0.01,
                "stop_reason": reason,
                "test_overall_gain": tg,
                "test_weak_group_gain": tg,
                "test_targeted_gain": tg,
            })

    fix_df = pl.DataFrame(rows)
    pq_path = tmp_path / "fixture_bench.parquet"
    fix_df.write_parquet(pq_path)
    pq_path.with_suffix(".summary.json").write_text(
        json.dumps({
            "mode": "tiny",
            "n_rows": 500,
            "effective_settings": {
                "benchmark_seed": 77,
                "chooser_max_attempts": 3,
                "detector_min_group_size": 30,
                "repair_isolation": "inproc",
                "split_ratios": [0.5, 0.15, 0.2, 0.15],
                "verifier_bootstrap_resamples": 100,
                "verifier_max_harm_tolerance": 0.02,
            },
            "generation_stats": [
                {"failure_family": "subgroup", "model_family": "logreg", "generated": 4, "materialized": 2, "quota": 6, "materialization_rate": 0.5},
                {"failure_family": "noise", "model_family": "lightgbm", "generated": 6, "materialized": 1, "quota": 6, "materialization_rate": 0.1667},
            ],
        }),
        encoding="utf-8",
    )

    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        f"# Test README\n\n{README_RESULTS_BEGIN}\nstale\n{README_RESULTS_END}\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "report.md"
    outcomes_dir = tmp_path / "outcomes_data"
    res = export_benchmark_report(
        benchmark_parquet_path=pq_path,
        scaling_parquet_path=None,
        scaling_json_path=Path("docs/reports/data/scaling_results.json"),
        calibration_json_path=Path("docs/reports/data/calibration_studies.json"),
        markdown_path=report_path,
        data_export_dir=tmp_path / "exports",
        outcomes_csv_dir=outcomes_dir,
        charts_dir=tmp_path / "charts",
        readme_path=readme_path,
        bootstrap_resamples=40,
        seed=77,
    )

    rep_text = report_path.read_text(encoding="utf-8")
    rm_text = readme_path.read_text(encoding="utf-8")
    rm_block = rm_text.split(README_RESULTS_BEGIN, 1)[1].split(README_RESULTS_END, 1)[0]

    # (a) Independently verify counts, provenance, clean-spec sum invariant, and Why X/Y
    expected_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()
    assert f"`{pq_path.name}`" in rep_text
    assert f"`{expected_sha}`" in rep_text
    assert "**Seed:** `77`" in rep_text
    assert "**Scenario count:** `6`" in rep_text
    assert BORDERLINE_VARIABILITY_CAVEAT in rep_text
    assert BORDERLINE_VARIABILITY_CAVEAT in rm_block
    assert "fixed_playbook_v2`: **not yet run**" in rep_text
    assert "synth_credit_tabular_10k` (`>=10,000`-row extra stratum): **not yet run**" in rep_text

    # Recompute clean spec strata sum == overall clean false alarms
    clean_spec = summarize_clean_false_alarms_by_spec(fix_df, policy="fixed_playbook")
    assert clean_spec["well_specified"]["n"] + clean_spec["misspecified"]["n"] == clean_spec["total"]["n"] == 3
    assert (
        clean_spec["well_specified"]["false_alarms"] + clean_spec["misspecified"]["false_alarms"]
        == clean_spec["total"]["false_alarms"]
        == 2
    )
    assert "`1/2` (50.0%)" in rep_text
    assert "`1/1` (100.0%)" in rep_text
    assert "`2/3` (66.7%)" in rep_text

    # Why X/Y dynamic heading
    why = summarize_outcome_causes(fix_df)
    assert f"## Why {why['primary_accepted']}/{why['n_scenarios']}" in rep_text
    assert f"### Why {why['primary_accepted']}/{why['n_scenarios']}" in rm_block

    # Committed outcomes CSV schema & row count
    assert res.outcomes_csv_path is not None and res.outcomes_csv_path.exists()
    out_csv = pl.read_csv(res.outcomes_csv_path)
    assert out_csv.columns == ["scenario_id", "policy", "status", "accepted"]
    assert out_csv.height == 30

    # (b) README headline policy & stratum numbers equal report numbers
    for pol in policies:
        sub = fix_df.filter(pl.col("policy") == pol)
        acc = sub.filter(pl.col("accepted")).height
        rate = format_rate_percent(acc, sub.height)
        prefix = f"| `{pol}` | {sub.height} | {acc} | {rate}"
        assert prefix in rep_text
        assert prefix in rm_block
        stratum_cell = f"| `{pol}` | {acc}/{sub.height} ({rate}) |"
        assert stratum_cell in rep_text
        assert stratum_cell in rm_block

    # (c) Scaling table uses stage-accurate input scope/cap instead of uniform 0.200 sampling_rate
    assert "| Rows | Stage | File (MB) | Input Scope / Cap |" in rep_text
    assert "| Sampling Rate |" not in rep_text
    assert "| 100000 | `split` | 2.46 | 1.000 (uncapped) |" in rep_text
    assert "| 100000 | `refit_repair` | 2.46 | <= 50,000/split |" in rep_text
    assert "| 100000 | `noise_repair` | 2.46 | <= 50,000/split |" in rep_text
    assert "| 100000 | `threshold_repair` | 2.46 | <= 50,000/split |" in rep_text
    assert "| 100000 | `verifier` | 2.46 | 1.000 of holdout (20% of rows) |" in rep_text
    assert "| 100000 | `full_pipeline` | 2.46 | mixed (per-stage caps) |" in rep_text
    assert "| 100000 | `noise_detector` | 2.46 | <= 20,000/split |" in rep_text
    assert "| 100000 | `shift_detector` | 2.46 | <= 20,000/split; AUC 3,000/split |" in rep_text
    assert "| 100000 | `diagnostics` | 2.46 | <= 20,000/split; SHAP 1,000, perm 2,000 |" in rep_text


def test_no_hardcoded_ci_or_narrative_numbers_in_report_source() -> None:
    """Guard against re-introducing hardcoded numbers-with-CI strings in report.py narrative."""
    import re

    ci_pattern = re.compile(r"\d[^`\"\n]{0,40}\[\s*[+-]?\d+\.?\d*%?\s*,\s*[+-]?\d+\.?\d*%?\s*\]")
    for path in (
        Path("src/modelmedic/benchmark/report.py"),
        Path("src/modelmedic/benchmark/outcome_classification.py"),
    ):
        src = path.read_text(encoding="utf-8")
        matches = ci_pattern.findall(src)
        assert matches == [], f"Hardcoded number-with-CI pattern found in {path}: {matches}"


def test_committed_docs_and_calibration_data_consistent() -> None:
    """Verify committed README block, M2_benchmark_report.md, and g1_outcomes_42.csv agree."""
    import json

    from modelmedic.benchmark.outcome_classification import summarize_clean_false_alarms_by_spec
    from modelmedic.benchmark.report import README_RESULTS_BEGIN, README_RESULTS_END

    rep = Path("docs/reports/M2_benchmark_report.md").read_text(encoding="utf-8")
    rm = Path("README.md").read_text(encoding="utf-8")
    rm_block = rm.split(README_RESULTS_BEGIN, 1)[1].split(README_RESULTS_END, 1)[0]

    # Calibration & scaling committed JSONs exist, parse, and carry explicit source fields
    cal = json.loads(Path("docs/reports/data/calibration_studies.json").read_text(encoding="utf-8"))
    sc = json.loads(Path("docs/reports/data/scaling_results.json").read_text(encoding="utf-8"))
    assert cal["d2_verifier_calibration"]["false_accept"]["total"] == 105
    assert len(sc["rows"]) == 30

    entries_with_source: list[dict[str, object]] = [
        cal["d1_detector_studies"],
        *cal["d1_detector_studies"]["detectors"],
        cal["d1_detector_studies"]["b5b_detector_grid"],
        cal["d2_verifier_calibration"],
        cal["d2_verifier_calibration"]["false_accept"],
        cal["d2_verifier_calibration"]["winners_curse"],
        *cal["d2_verifier_calibration"]["power_vs_holdout_size"],
        cal["ec_offline_chooser"],
    ]
    for entry in entries_with_source:
        src_val = str(entry.get("source", ""))
        assert src_val, f"Missing source provenance field on calibration entry: {entry}"
        assert "sha256:" in src_val or src_val.startswith("transcribed from ")
        assert " - not re-verified" in src_val or "sha256:" in src_val

    # Committed per-scenario CSV reproduces headline accepted counts
    out_csv = pl.read_csv("docs/reports/data/g1_outcomes_42.csv")
    assert out_csv.columns == ["scenario_id", "policy", "status", "accepted"]
    assert out_csv.select("scenario_id").n_unique() == 99
    for pol in sorted({str(p) for p in out_csv["policy"].to_list()}):
        sub = out_csv.filter(pl.col("policy") == pol)
        acc = sub.filter(pl.col("accepted")).height
        rate = format_rate_percent(acc, sub.height)
        assert f"| `{pol}` | {sub.height} | {acc} | {rate}" in rep
        assert f"| `{pol}` | {sub.height} | {acc} | {rate}" in rm_block

    # Every line inside README Policy & Stratum tables matches report verbatim
    for line in rm_block.splitlines():
        if line.startswith("| `") and line.count("|") >= 6:
            # First 6 columns of main policy table and all columns of stratum table appear in report
            prefix = "|".join(line.split("|")[:6])
            assert prefix in rep, f"README row out of sync with report: {line}"

    # If local benchmark parquet exists, clean-spec sum invariant holds on real data too
    real_pq = Path("data/benchmarks/benchmark_runs_medium.parquet")
    if real_pq.exists():
        real_df = pl.read_parquet(real_pq)
        cs = summarize_clean_false_alarms_by_spec(real_df, policy="fixed_playbook")
        assert cs["well_specified"]["n"] + cs["misspecified"]["n"] == cs["total"]["n"]
        assert (
            cs["well_specified"]["false_alarms"] + cs["misspecified"]["false_alarms"]
            == cs["total"]["false_alarms"]
        )


def test_sync_calibration_artifacts_fixture_and_failures(tmp_path: Path) -> None:
    """Verify calibration artifact sync copies files, checks counts, updates hashes, and fails loudly."""
    import hashlib
    import json

    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact
    from scripts.sync_calibration_artifacts import sync_calibration_artifacts

    runs_dir = tmp_path / "runs"
    dest_dir = tmp_path / "dest_runs"
    cal_path = tmp_path / "calibration_studies.json"

    cal_payload = {
        "d1_detector_studies": {
            "source": "transcribed from de9c515:docs/M2_TRACKER.md - not re-verified",
            "b5b_detector_grid": {"source": "data/detector_scores.csv (sha256: abc)"},
            "detectors": [
                {
                    "detector": "subgroup_detector",
                    "clean_fp_count": 0,
                    "clean_fp_total": 4,
                    "source": "transcribed from de9c515:docs/M2_TRACKER.md - not re-verified",
                },
                {
                    "detector": "unbacked_detector",
                    "clean_fp_count": 0,
                    "clean_fp_total": 2,
                    "source": "transcribed from deadbeef:docs/M2_TRACKER.md - not re-verified",
                },
            ],
        },
        "d2_verifier_calibration": {
            "source": "transcribed from 56dd6c3:docs/M2_TRACKER.md - not re-verified",
            "false_accept": {
                "count": 0,
                "total": 5,
                "source": "transcribed from 56dd6c3:docs/M2_TRACKER.md - not re-verified",
            },
            "winners_curse": {
                "count": 0,
                "total": 4,
                "source": "transcribed from 56dd6c3:docs/M2_TRACKER.md - not re-verified",
            },
            "power_vs_holdout_size": [
                {
                    "holdout_pct": "20%",
                    "far_count": 0,
                    "far_total": 3,
                    "tar_noise_count": 1,
                    "tar_noise_total": 3,
                    "tar_subgroup_count": 1,
                    "tar_subgroup_total": 3,
                    "source": "transcribed from 56dd6c3:docs/M2_TRACKER.md - not re-verified",
                }
            ],
        },
    }
    cal_path.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

    # 1. Missing artifact fails loudly
    with pytest.raises(FileNotFoundError, match="d1_subgroup_b1b_clean_fp.json"):
        sync_calibration_artifacts(
            runs_dir=runs_dir,
            dest_runs_dir=dest_dir,
            calibration_json_path=cal_path,
            required_files=("d1_subgroup_b1b_clean_fp.json",),
        )

    # 2. Emit synthetic artifacts matching counts
    p1 = write_calibration_artifact(
        "d1_subgroup_b1b_clean_fp",
        categories={"clean_fp": {"count": 0, "total": 4, "rate": 0.0}},
        trials=[{"seed": s, "flagged": False} for s in range(4)],
        settings={"verifier_bootstrap_resamples": 200},
        out_dir=runs_dir,
    )
    p2 = write_calibration_artifact(
        "d2_verifier_calibration",
        categories={
            "false_accept": {"count": 0, "total": 5, "rate": 0.0},
            "winners_curse": {"count": 0, "total": 4, "rate": 0.0},
        },
        trials=[{"category": "fa_retrain", "seed": 1, "accepted": False}],
        settings={"verifier_bootstrap_resamples": 200},
        out_dir=runs_dir,
    )
    p3 = write_calibration_artifact(
        "d2_power_vs_vault_size",
        categories={
            "power_by_holdout": {
                "20%": {
                    "far_count": 0,
                    "far_total": 3,
                    "tar_noise_count": 1,
                    "tar_noise_total": 3,
                    "tar_subgroup_count": 1,
                    "tar_subgroup_total": 3,
                }
            }
        },
        trials=[{"holdout_pct": "20%", "seed": 1, "accepted": True}],
        settings={"verifier_bootstrap_resamples": 200},
        out_dir=runs_dir,
    )
    assert p1 is not None and p2 is not None and p3 is not None
    raw_p1 = json.loads(p1.read_text(encoding="utf-8"))
    assert set(raw_p1.keys()) >= {"study", "git_commit", "timestamp_utc", "settings", "categories", "trials"}

    req = ("d1_subgroup_b1b_clean_fp.json", "d2_verifier_calibration.json", "d2_power_vs_vault_size.json")
    synced = sync_calibration_artifacts(
        runs_dir=runs_dir,
        dest_runs_dir=dest_dir,
        calibration_json_path=cal_path,
        required_files=req,
    )
    assert set(synced.keys()) == set(req)

    updated = json.loads(cal_path.read_text(encoding="utf-8"))
    expected_sha1 = hashlib.sha256((dest_dir / "d1_subgroup_b1b_clean_fp.json").read_bytes()).hexdigest()
    expected_sha2 = hashlib.sha256((dest_dir / "d2_verifier_calibration.json").read_bytes()).hexdigest()
    expected_sha3 = hashlib.sha256((dest_dir / "d2_power_vs_vault_size.json").read_bytes()).hexdigest()

    sub_src = updated["d1_detector_studies"]["detectors"][0]["source"]
    assert expected_sha1 in sub_src
    assert (dest_dir / "d1_subgroup_b1b_clean_fp.json").as_posix() in sub_src
    # Entry without an artifact preserves its transcribed label
    assert updated["d1_detector_studies"]["detectors"][1]["source"] == (
        "transcribed from deadbeef:docs/M2_TRACKER.md - not re-verified"
    )
    assert updated["d2_verifier_calibration"]["false_accept"]["source"] == (
        f"{(dest_dir / 'd2_verifier_calibration.json').as_posix()} (sha256: {expected_sha2})"
    )
    assert updated["d2_verifier_calibration"]["power_vs_holdout_size"][0]["source"] == (
        f"{(dest_dir / 'd2_power_vs_vault_size.json').as_posix()} (sha256: {expected_sha3})"
    )

    # 3. Mismatched count fails loudly
    write_calibration_artifact(
        "d1_subgroup_b1b_clean_fp",
        categories={"clean_fp": {"count": 1, "total": 4, "rate": 0.25}},
        trials=[],
        settings={},
        out_dir=runs_dir,
    )
    with pytest.raises(ValueError, match="Count mismatch for subgroup_detector.clean_fp"):
        sync_calibration_artifacts(
            runs_dir=runs_dir,
            dest_runs_dir=dest_dir,
            calibration_json_path=cal_path,
            required_files=req,
        )


def test_calibration_artifact_path_repo_anchored_env_and_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify calibration artifact path ignores cwd, honors CALIBRATION_ARTIFACT_DIR, and warns on errors."""
    import logging

    from modelmedic.benchmark.calibration_artifacts import (
        DEFAULT_CALIBRATION_RUNS_DIR,
        resolve_calibration_runs_dir,
        write_calibration_artifact,
    )

    monkeypatch.delenv("CALIBRATION_ARTIFACT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    resolved_default = resolve_calibration_runs_dir()
    assert resolved_default.is_absolute()
    assert resolved_default == DEFAULT_CALIBRATION_RUNS_DIR
    assert resolved_default.parent.parent != tmp_path

    # Env var override works even under a shifted cwd
    env_dir = tmp_path / "env_cal_runs"
    monkeypatch.setenv("CALIBRATION_ARTIFACT_DIR", str(env_dir))
    assert resolve_calibration_runs_dir() == env_dir
    out = write_calibration_artifact(
        "test_env_override",
        categories={"check": {"count": 1, "total": 1}},
        trials=[],
        settings={"seed": 1},
    )
    assert out == env_dir / "test_env_override.json" and out.exists()

    # Failure logs a warning and returns None instead of raising
    def _boom(*_a: object, **_kw: object) -> None:
        raise OSError("disk full simulated")

    monkeypatch.setattr(Path, "replace", _boom)
    with caplog.at_level(logging.WARNING):
        failed = write_calibration_artifact(
            "test_write_fail",
            categories={},
            trials=[],
            settings={},
            out_dir=tmp_path / "fail_dir",
        )
    assert failed is None
    assert any("Failed to write calibration artifact test_write_fail" in rec.message for rec in caplog.records)


def test_section_b_header_and_readme_derive_from_calibration_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Section (b) and README status derive Measured / Recorded / Partly measured from source fields."""
    import json

    from modelmedic.benchmark import export_benchmark_report
    from modelmedic.benchmark.report import README_RESULTS_BEGIN, README_RESULTS_END

    monkeypatch.setattr("modelmedic.benchmark.report._try_import_matplotlib", lambda: None)

    tiny_df = pl.DataFrame([
        {
            "scenario_id": "sc_1",
            "dataset_name": "synth_binary_subpop",
            "model_family": "logreg",
            "failure_family": "clean",
            "failure_mode": "clean",
            "severity": 0.0,
            "seed": 42,
            "materialized": False,
            "materialized_drop": 0.0,
            "model_well_specified": False,
            "policy": "fixed_playbook",
            "chooser_min_expected_gain": 0.0,
            "run_id": "r_1",
            "final_status": "NO_FAILURE_DETECTED",
            "accepted": False,
            "verifier_gain": 0.0,
            "verifier_harm": 0.0,
            "final_gain": 0.0,
            "attempts_count": 0,
            "attempts_json": "[]",
            "time_sec": 0.1,
            "stop_reason": "No failure",
            "test_overall_gain": 0.0,
            "test_weak_group_gain": 0.0,
            "test_targeted_gain": 0.0,
        }
    ])

    art_src = "docs/reports/data/calibration_runs/d2_verifier_calibration.json (sha256: deadbeef)"
    tr_src = "transcribed from 56dd6c3:docs/M2_TRACKER.md - not re-verified"

    def _run_case(case_name: str, fa_src: str, wc_src: str, pwr_src: str) -> tuple[str, str]:
        cal_file = tmp_path / f"cal_{case_name}.json"
        cal_file.write_text(
            json.dumps({
                "d2_verifier_calibration": {
                    "source": fa_src,
                    "provenance": {"source_tests": ["tests/test_verifier.py"], "date": "2026-12-05", "verifier_bootstrap_resamples": 200},
                    "false_accept": {"count": 0, "total": 105, "rate": 0.0, "wilson_ci": [0.0, 0.035], "source": fa_src},
                    "winners_curse": {"count": 0, "total": 108, "rate": 0.0, "wilson_ci": [0.0, 0.034], "source": wc_src},
                    "power_vs_holdout_size": [
                        {
                            "holdout_pct": "20%",
                            "split": "50/15/20/15",
                            "far_count": 0,
                            "far_total": 30,
                            "far_rate": 0.0,
                            "tar_noise_count": 10,
                            "tar_noise_total": 30,
                            "tar_noise_rate": 0.3333,
                            "tar_noise_wilson_ci": [0.192, 0.512],
                            "tar_subgroup_count": 6,
                            "tar_subgroup_total": 30,
                            "tar_subgroup_rate": 0.2,
                            "tar_subgroup_wilson_ci": [0.095, 0.373],
                            "source": pwr_src,
                        }
                    ],
                }
            }),
            encoding="utf-8",
        )
        rep_md = tmp_path / f"rep_{case_name}.md"
        rm_md = tmp_path / f"README_{case_name}.md"
        rm_md.write_text(f"{README_RESULTS_BEGIN}\n{README_RESULTS_END}\n", encoding="utf-8")
        export_benchmark_report(
            benchmark_df=tiny_df,
            scaling_parquet_path=tmp_path / "no_scale.parquet",
            calibration_json_path=cal_file,
            markdown_path=rep_md,
            data_export_dir=tmp_path / f"exp_{case_name}",
            charts_dir=tmp_path / f"ch_{case_name}",
            readme_path=rm_md,
            bootstrap_resamples=20,
        )
        return rep_md.read_text(encoding="utf-8"), rm_md.read_text(encoding="utf-8")

    # 1. All artifact-backed
    rep_all, rm_all = _run_case("all_art", art_src, art_src, art_src)
    assert "| Check | Measured (artifact-backed) | 95% Wilson CI |" in rep_all
    assert "; Measured (artifact-backed);" in rm_all

    # 2. All transcribed
    rep_tr, rm_tr = _run_case("all_tr", tr_src, tr_src, tr_src)
    assert "| Check | Recorded (transcribed, not re-verified) | 95% Wilson CI |" in rep_tr
    assert "; Recorded (transcribed, not re-verified);" in rm_tr

    # 3. Mixed -> Partly measured + lists which entries are which
    rep_mix, rm_mix = _run_case("mixed", art_src, tr_src, art_src)
    assert "| Check | Partly measured | 95% Wilson CI |" in rep_mix
    expected_detail = (
        "Partly measured (artifact-backed: false_accept, power_vs_holdout_size[20%]; "
        "transcribed, not re-verified: winners_curse)"
    )
    assert expected_detail in rep_mix
    assert expected_detail in rm_mix


def test_calibration_artifact_serializes_numpy_path_set_and_warns_on_unserializable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify calibration artifacts serialize numpy/Path/set values and log named warning on failure."""
    import json
    import logging

    import numpy as np

    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact

    out_path = write_calibration_artifact(
        "numpy_types_study",
        categories={
            "counts": {"count": np.int64(7), "rate": np.float64(0.35), "ok": np.bool_(True)},
        },
        trials=[
            {
                "vec": np.array([1, 2, 3]),
                "artifact_dir": Path("data/sub/file.parquet"),
                "tags": {"b", "a"},
            }
        ],
        settings={"seed": np.int64(42), "thr": np.float64(0.05)},
        out_dir=tmp_path,
    )
    assert out_path is not None and out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    cnt = loaded["categories"]["counts"]["count"]
    rate = loaded["categories"]["counts"]["rate"]
    ok = loaded["categories"]["counts"]["ok"]
    vec = loaded["trials"][0]["vec"]
    art_dir = loaded["trials"][0]["artifact_dir"]
    tags = loaded["trials"][0]["tags"]

    assert cnt == 7 and type(cnt) is int
    assert rate == 0.35 and type(rate) is float
    assert ok is True and type(ok) is bool
    assert vec == [1, 2, 3] and type(vec) is list and all(type(x) is int for x in vec)
    assert art_dir == "data/sub/file.parquet" and type(art_dir) is str
    assert tags == ["a", "b"] and type(tags) is list
    assert type(loaded["settings"]["seed"]) is int and loaded["settings"]["seed"] == 42

    class _Opaque:
        pass

    with caplog.at_level(logging.WARNING):
        bad = write_calibration_artifact(
            "broken_payload_study",
            categories={},
            trials=[{"bad": _Opaque()}],
            settings={},
            out_dir=tmp_path,
        )
    assert bad is None
    assert any(
        "broken_payload_study" in rec.message and "not JSON serializable" in rec.message
        for rec in caplog.records
    )


def test_runner_union_schema_and_stale_resume_invalidation(
    tiny_offline_bundle: tuple[Path, Path], tmp_path: Path
) -> None:
    """Verify union DataFrame schema handles missing keys and stale resume caches are invalidated."""
    from modelmedic.benchmark.runner import _rows_to_benchmark_df
    from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry

    # 1. Mixed keys across rows build cleanly with missing cells as None
    mixed_df = _rows_to_benchmark_df([
        {
            "scenario_id": "sc_old",
            "policy": "fixed_playbook",
            "final_status": "no_failure_detected",
            "accepted": False,
        },
        {
            "scenario_id": "sc_new",
            "policy": "fixed_playbook",
            "final_status": "accepted_awaiting_approval",
            "accepted": True,
            "model_well_specified": True,
            "test_targeted_gain": 0.05,
            "extra_custom_col": "hello",
        },
    ])
    assert mixed_df.height == 2
    assert mixed_df["model_well_specified"].to_list() == [None, True]
    assert mixed_df["extra_custom_col"].to_list() == [None, "hello"]

    off_pq, _ = tiny_offline_bundle
    settings = _tiny_bench_settings(tmp_path)
    out_pq = tmp_path / "bench_stale.parquet"
    work_dir = tmp_path / "work_stale"
    fast_reg = RepairRegistry()
    for rname in ("group_balance", "downweight_noise"):
        fast_reg.register(DEFAULT_REGISTRY.get(rname))

    logs_legacy: list[str] = []
    # 2. Seed a legacy JSONL cache lacking model_well_specified and schema_version
    out_pq.with_suffix(".jsonl").write_text(
        json.dumps({"scenario_id": "legacy_sc", "policy": "fixed_playbook", "final_status": "ok", "accepted": False})
        + "\n",
        encoding="utf-8",
    )
    res_legacy = run_benchmark_grid(
        out_parquet_path=out_pq,
        work_dir=work_dir,
        offline_grid_path=off_pq,
        app_settings=settings,
        mode="tiny",
        datasets=("synth_binary_subpop",),
        families=("logreg",),
        quota_per_cell=1,
        clean_quota=0,
        max_seed_tries=1,
        n_rows=250,
        scenario_slice=(0, 1),
        ablation_min_expected_gains=(),
        registry=fast_reg,
        progress_callback=logs_legacy.append,
        resume=True,
        seed=42,
        verbose=False,
    )
    assert any("Discarding 1 stale cached row(s)" in line and "schema_version/missing_columns" in line for line in logs_legacy)
    assert "legacy_sc" not in res_legacy.results_df["scenario_id"].to_list()
    assert "fixed_playbook" in res_legacy.results_df["policy"].to_list()
    assert "smart" not in res_legacy.results_df["policy"].to_list()

    # 3. Policy list gains "smart" on resume -> detects policy_set mismatch & recomputes cleanly
    logs_pol: list[str] = []
    res_expanded = run_benchmark_grid(
        out_parquet_path=out_pq,
        work_dir=work_dir,
        offline_grid_path=off_pq,
        app_settings=settings,
        mode="tiny",
        datasets=("synth_binary_subpop",),
        families=("logreg",),
        quota_per_cell=1,
        clean_quota=0,
        max_seed_tries=1,
        n_rows=250,
        scenario_slice=(0, 1),
        ablation_min_expected_gains=(0.0,),
        registry=fast_reg,
        progress_callback=logs_pol.append,
        resume=True,
        seed=42,
        verbose=False,
    )
    assert any("Discarding" in line and "policy_set" in line for line in logs_pol)
    assert {"smart", "fixed_playbook", "fixed_playbook_v2", "random", "try_everything", "do_nothing"} <= set(
        res_expanded.results_df["policy"].to_list()
    )


def test_scenario_injector_writes_ledger_to_scoped_work_dir(
    tiny_offline_bundle: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify shift scenario_build audit logs write to benchmark work_dir, not global DATA_DIR."""
    from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry

    global_data = tmp_path / "global_data"
    global_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(global_data))

    off_pq, _ = tiny_offline_bundle
    settings = _tiny_bench_settings(tmp_path)
    work_dir = tmp_path / "scoped_work"
    fast_reg = RepairRegistry()
    for rname in ("group_balance", "downweight_noise"):
        fast_reg.register(DEFAULT_REGISTRY.get(rname))

    summary = run_benchmark_grid(
        out_parquet_path=tmp_path / "shift_bench.parquet",
        work_dir=work_dir,
        offline_grid_path=off_pq,
        app_settings=settings,
        mode="tiny",
        datasets=("synth_binary_subpop",),
        families=("logreg",),
        quota_per_cell=1,
        clean_quota=0,
        max_seed_tries=8,
        n_rows=600,
        ablation_min_expected_gains=(),
        registry=fast_reg,
        seed=42,
        verbose=False,
    )
    assert summary.results_df.filter(pl.col("failure_family") == "shift").height > 0
    scoped_ledger = VaultAccess(ledger_path=work_dir / "vault_ledger.db")
    assert any(e.run_id.startswith("scenario_build:") for e in scoped_ledger.audit_log)
    assert not (global_data / "vault_ledger.db").exists()


def test_real_data_guard_detects_mutations(tmp_path: Path) -> None:
    """Verify protected real data/ snapshot helper detects created, modified, or removed files."""
    from conftest import _assert_protected_data_unchanged, _snapshot_protected_data

    fake_root = tmp_path / "repo"
    (fake_root / "data" / "benchmarks").mkdir(parents=True)
    (fake_root / "data" / "calibration_runs").mkdir(parents=True)
    (fake_root / "data" / "benchmarks" / "bench.parquet").write_bytes(b"v1")

    before = _snapshot_protected_data(fake_root, include_hashes=True)
    # Allowed calibration_runs writes and harness logs/txt under data/benchmarks do not trigger guard
    (fake_root / "data" / "calibration_runs" / "d1.json").write_text("{}", encoding="utf-8")
    (fake_root / "data" / "benchmarks" / "slow_run.log").write_text("ok\n", encoding="utf-8")
    (fake_root / "data" / "benchmarks" / "final_checks.txt").write_text("ok\n", encoding="utf-8")
    _assert_protected_data_unchanged(
        before, _snapshot_protected_data(fake_root, include_hashes=True), scope_label="test"
    )

    # Changes to parquet, jsonl, db, json, csv under data/benchmarks fail loudly
    for ext, payload in (
        ("parquet", b"p2"),
        ("jsonl", b"{}\n"),
        ("db", b"sqlite"),
        ("json", b"{}"),
        ("csv", b"a,b\n1,2\n"),
    ):
        snap_before = _snapshot_protected_data(fake_root, include_hashes=True)
        target = fake_root / "data" / "benchmarks" / f"artifact.{ext}"
        target.write_bytes(payload)
        with pytest.raises(AssertionError, match=f"artifact\\.{ext}"):
            _assert_protected_data_unchanged(
                snap_before, _snapshot_protected_data(fake_root, include_hashes=True), scope_label="test"
            )
        target.unlink()

    # Creating real data/vault_ledger.db fails loudly
    (fake_root / "data" / "vault_ledger.db").write_bytes(b"sqlite")
    with pytest.raises(AssertionError, match="vault_ledger.db"):
        _assert_protected_data_unchanged(
            before, _snapshot_protected_data(fake_root, include_hashes=True), scope_label="test"
        )


def test_sync_calibration_artifacts_shift_mismatch_and_reconcile(tmp_path: Path) -> None:
    """Dry-run lists every shift_detector mismatch; sync fails until calibration_studies.json matches."""
    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact
    from scripts.sync_calibration_artifacts import (
        collect_calibration_mismatches,
        sync_calibration_artifacts,
    )

    runs_dir = tmp_path / "runs"
    dest_dir = tmp_path / "dest"
    cal_path = tmp_path / "calibration_studies.json"

    write_calibration_artifact(
        "d1_shift_c4b_tilt_power_fp",
        categories={
            "tilt_detection": {"count": 41, "total": 43, "rate": 0.953488},
            "same_size_clean_fp": {"count": 0, "total": 43, "rate": 0.0},
        },
        trials=[],
        settings={},
        out_dir=runs_dir,
    )
    cal_payload = {
        "d1_detector_studies": {
            "detectors": [
                {
                    "detector": "shift_detector",
                    "targeted_power": 1.0,
                    "targeted_power_label": "100.0% (40/40 on data_shift_tilt, Wilson [91.2%, 100.0%])",
                    "clean_fp_count": 0,
                    "clean_fp_total": 40,
                    "clean_fp_rate": 0.0,
                    "clean_fp_label": "0/40 (0.0%, Wilson [0.0%, 8.8%])",
                    "source": "transcribed from 9d17b91:docs/M2_TRACKER.md - not re-verified",
                }
            ]
        }
    }
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")

    req = ("d1_shift_c4b_tilt_power_fp.json",)
    mismatches = collect_calibration_mismatches(
        runs_dir=runs_dir,
        calibration_json_path=cal_path,
        required_files=req,
    )
    assert len(mismatches) == 2
    assert any("shift_detector.clean_fp" in m and "0/43" in m for m in mismatches)
    assert any("shift_detector.tilt_detection" in m and "41/43" in m for m in mismatches)

    with pytest.raises(ValueError, match="Count mismatch for shift_detector.clean_fp"):
        sync_calibration_artifacts(
            runs_dir=runs_dir,
            dest_runs_dir=dest_dir,
            calibration_json_path=cal_path,
            required_files=req,
        )

    # Reconcile calibration_studies.json to artifact truth -> dry-run and sync both succeed
    det = cal_payload["d1_detector_studies"]["detectors"][0]
    det["targeted_power"] = 0.9535
    det["targeted_power_label"] = "95.3% (41/43 on data_shift_tilt, Wilson [84.5%, 98.7%])"
    det["clean_fp_total"] = 43
    det["clean_fp_label"] = "0/43 (0.0%, Wilson [0.0%, 8.2%])"
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")

    assert (
        collect_calibration_mismatches(
            runs_dir=runs_dir,
            calibration_json_path=cal_path,
            required_files=req,
        )
        == []
    )
    synced = sync_calibration_artifacts(
        runs_dir=runs_dir,
        dest_runs_dir=dest_dir,
        calibration_json_path=cal_path,
        required_files=req,
    )
    assert "d1_shift_c4b_tilt_power_fp.json" in synced
    updated = json.loads(cal_path.read_text(encoding="utf-8"))
    assert "sha256:" in updated["d1_detector_studies"]["detectors"][0]["source"]


def test_sync_calibration_artifacts_rejects_unanchored_count_substring(tmp_path: Path) -> None:
    """An expected '5/20' must not match '15/20' or '5/200' in targeted_power_label."""
    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact
    from scripts.sync_calibration_artifacts import (
        collect_calibration_mismatches,
        sync_calibration_artifacts,
    )

    runs_dir = tmp_path / "runs"
    dest_dir = tmp_path / "dest"
    cal_path = tmp_path / "calibration_studies.json"

    write_calibration_artifact(
        "d1_noise_b2_clean_fp",
        categories={"clean_fp": {"count": 0, "total": 20, "rate": 0.0}},
        trials=[],
        settings={},
        out_dir=runs_dir,
    )
    write_calibration_artifact(
        "d1_noise_c3b_asymmetric_power",
        categories={
            "asymmetric_p_0_20": {"count": 5, "total": 20, "rate": 0.25},
            "asymmetric_p_0_30": {"count": 20, "total": 20, "rate": 1.0},
        },
        trials=[],
        settings={},
        out_dir=runs_dir,
    )
    write_calibration_artifact(
        "d1_shift_c4b_tilt_power_fp",
        categories={
            "tilt_detection": {"count": 5, "total": 20, "rate": 0.25},
            "same_size_clean_fp": {"count": 0, "total": 20, "rate": 0.0},
        },
        trials=[],
        settings={},
        out_dir=runs_dir,
    )

    cal_payload = {
        "d1_detector_studies": {
            "detectors": [
                {
                    "detector": "noise_detector",
                    "targeted_power": 0.75,
                    "targeted_power_label": "75.0% (15/20 at >=20% injected noise)",
                    "clean_fp_count": 0,
                    "clean_fp_total": 20,
                    "source": "transcribed from test:docs/M2_TRACKER.md - not re-verified",
                },
                {
                    "detector": "shift_detector",
                    "targeted_power": 0.75,
                    "targeted_power_label": "75.0% (15/20 on data_shift_tilt)",
                    "clean_fp_count": 0,
                    "clean_fp_total": 20,
                    "source": "transcribed from test:docs/M2_TRACKER.md - not re-verified",
                },
            ]
        }
    }
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")

    req = (
        "d1_noise_b2_clean_fp.json",
        "d1_noise_c3b_asymmetric_power.json",
        "d1_shift_c4b_tilt_power_fp.json",
    )
    mismatches = collect_calibration_mismatches(
        runs_dir=runs_dir,
        calibration_json_path=cal_path,
        required_files=req,
    )
    assert len(mismatches) == 2
    assert any("noise_detector.targeted_power" in m for m in mismatches)
    assert any("shift_detector.tilt_detection" in m for m in mismatches)

    with pytest.raises(ValueError, match="Count mismatch for noise_detector.targeted_power"):
        sync_calibration_artifacts(
            runs_dir=runs_dir,
            dest_runs_dir=dest_dir,
            calibration_json_path=cal_path,
            required_files=req,
        )

    # Also reject denominator suffix substring ('5/200' when expecting '5/20')
    cal_payload["d1_detector_studies"]["detectors"][0]["targeted_power_label"] = (
        "25.0% (5/20 at >=20% injected noise)"
    )
    cal_payload["d1_detector_studies"]["detectors"][1]["targeted_power_label"] = (
        "2.5% (5/200 on data_shift_tilt)"
    )
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")
    mismatches_den = collect_calibration_mismatches(
        runs_dir=runs_dir,
        calibration_json_path=cal_path,
        required_files=req,
    )
    assert len(mismatches_den) == 1
    assert "shift_detector.tilt_detection" in mismatches_den[0]
    with pytest.raises(ValueError, match="Count mismatch for shift_detector.tilt_detection"):
        sync_calibration_artifacts(
            runs_dir=runs_dir,
            dest_runs_dir=dest_dir,
            calibration_json_path=cal_path,
            required_files=req,
        )

    # Exact '5/20' matches cleanly
    cal_payload["d1_detector_studies"]["detectors"][1]["targeted_power_label"] = (
        "25.0% (5/20 on data_shift_tilt)"
    )
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")
    assert (
        collect_calibration_mismatches(
            runs_dir=runs_dir,
            calibration_json_path=cal_path,
            required_files=req,
        )
        == []
    )
