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
def test_benchmark_medium_slow() -> None:
    """Powered medium benchmark at 20k rows (synth_credit_tabular at natural 1,400 rows)."""
    settings = AppSettings(
        data_dir=Path("data"),
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
        repair_isolation="inproc",
        chooser_grid_rows=20_000,
        chooser_max_attempts=3,
        verifier_bootstrap_resamples=100,
    )
    summary = run_benchmark_grid(
        mode="medium",
        offline_grid_path=Path("data") / "chooser_grid_medium.parquet",
        app_settings=settings,
        ablation_min_expected_gains=(0.0, 0.01),
        seed=42,
        verbose=True,
    )
    assert summary.results_df.height > 0


@pytest.mark.slow
def test_benchmark_full_slow() -> None:
    """Full benchmark run across all quotas and 20k-row datasets."""
    settings = AppSettings(
        data_dir=Path("data"),
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
        repair_isolation="inproc",
        chooser_grid_rows=20_000,
        chooser_max_attempts=3,
    )
    summary = run_benchmark_grid(
        mode="full",
        offline_grid_path=Path("data") / "chooser_grid_medium.parquet",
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


def test_build_report_requires_g2b_columns_and_finds_newest(tmp_path: Path) -> None:
    """Verify report builder reads newest data/benchmarks/*.parquet and fails loudly without G2b fields."""
    import os
    import time

    import polars as pl
    import pytest

    from modelmedic.benchmark import export_benchmark_report, find_latest_benchmark_parquet

    with pytest.raises(FileNotFoundError):
        find_latest_benchmark_parquet(tmp_path)

    older = tmp_path / "benchmark_runs_small.parquet"
    newer = tmp_path / "benchmark_runs_medium.parquet"
    df_bad = pl.DataFrame({"scenario_id": ["s1"], "policy": ["smart"]})
    df_bad.write_parquet(older)
    df_bad.write_parquet(newer)
    now = time.time()
    os.utime(older, (now - 10, now - 10))
    os.utime(newer, (now, now))
    assert find_latest_benchmark_parquet(tmp_path) == newer

    with pytest.raises(ValueError, match="test_targeted_gain"):
        export_benchmark_report(
            benchmark_parquet_path=newer,
            scaling_parquet_path=None,
            markdown_path=tmp_path / "out.md",
            data_export_dir=tmp_path / "exports",
            charts_dir=tmp_path / "charts",
        )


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
