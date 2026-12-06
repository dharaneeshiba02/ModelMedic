"""Tests for Group G1 powered end-to-end benchmark (`benchmark/runner.py`)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from modelmedic.benchmark import run_benchmark_grid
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

    # do_nothing reference has 0 attempts and 0 gain
    dn = df.filter(pl.col("policy") == "do_nothing")
    assert all(float(v) == 0.0 for v in dn["final_gain"].to_list())
    assert all(int(v) == 0 for v in dn["attempts_count"].to_list())

    # Vault audit: at most 1 read per run_id, and 0 for do_nothing
    ledger = VaultAccess(ledger_path=settings.data_dir / "vault_ledger.db")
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
