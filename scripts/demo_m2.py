"""Short runnable Milestone 2 demo: one accepted repair + one 'no safe repair, original kept'.

Uses DATABASE_URL (MySQL 8) by default; pass --temp-sqlite for a zero-setup local SQLite DB.
No LLM calls are made.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

import polars as pl
from dotenv import load_dotenv
from sqlalchemy.orm import Session

from alembic import command
from modelmedic.benchmark.formatting import format_rate_percent
from modelmedic.benchmark.report import find_latest_benchmark_parquet
from modelmedic.chooser.grid import _fit_family_adapter, _make_grid_dataset
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings, load_app_settings
from modelmedic.db.engine import build_alembic_config, get_engine
from modelmedic.db.repository import Repository
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.pipeline import run_repair_pipeline
from modelmedic.repairs.base import load_repair_splits
from modelmedic.types import PipelineResult, PipelineStatus, SplitName


def _read_fixed_playbook_accept_rate(benchmarks_dir: Path = Path("data/benchmarks")) -> str:
    """Read the fixed_playbook accept rate from the default medium Parquet (or newest), if present."""
    pq_path = benchmarks_dir / "benchmark_runs_medium.parquet"
    if not pq_path.exists():
        try:
            pq_path = find_latest_benchmark_parquet(benchmarks_dir)
        except FileNotFoundError:
            return (
                "not yet measured locally (no benchmark_runs_medium.parquet found in data/benchmarks/; "
                "run scripts/run_benchmark.py first)"
            )
    df = pl.read_parquet(pq_path).filter(pl.col("policy") == "fixed_playbook")
    if df.height == 0:
        return f"no fixed_playbook rows found in {pq_path.name}"
    n_tot = df.height
    n_acc = df.filter(pl.col("accepted")).height
    return f"{format_rate_percent(n_acc, n_tot)} ({n_acc}/{n_tot} scenarios in {pq_path.name})"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the ModelMedic Milestone 2 demo (no LLM calls)."
    )
    parser.add_argument(
        "--temp-sqlite",
        action="store_true",
        help="Use a temporary SQLite database instead of DATABASE_URL (for reviewers without MySQL).",
    )
    return parser.parse_args(argv)


def _run_case(
    *,
    label: str,
    model_family: str,
    injector_mode: Literal["noisy_labels_asymmetric", "uniform"],
    severity: float,
    seed: int,
    work_dir: Path,
    app_settings: AppSettings,
    repo: Repository,
    run_id: int,
) -> PipelineResult:
    ds_dir = work_dir / f"case_{run_id}_ds"
    inj_dir = work_dir / f"case_{run_id}_inj"
    manifest, ds_settings = _make_grid_dataset(
        "synth_binary_subpop",
        seed,
        ds_dir,
        target_rows=20_000,
        fast_mode=False,
        ratios=app_settings.split_ratios,
    )
    inj = inject_noisy_labels(
        manifest,
        ds_settings,
        mode=injector_mode,
        severity=severity,
        seed=seed,
        out_dir=inj_dir,
    )
    ov = inj.split_parquet_overrides
    pub_ov = {k: v for k, v in ov.items() if k in (SplitName.TRAIN, SplitName.VALIDATION)}
    tr_df, _, _ = load_repair_splits(
        manifest, ds_settings, split_parquet_overrides=pub_ov, max_rows=50_000, seed=seed
    )
    feat_cols = [c for c in tr_df.columns if c not in {ROW_ID_COL, ds_settings.target_column}]
    adapter = _fit_family_adapter(
        model_family,
        tr_df[feat_cols],
        tr_df[ds_settings.target_column].to_numpy(),
        seed=seed,
        n_jobs=1,
        fast_mode=False,
    )

    print(f"\n=== {label} ===")
    print(
        f"Scenario: synth_binary_subpop (20,000 rows, 50/15/20/15 split) | "
        f"model={model_family} | injector={injector_mode}@{severity:.2f} | seed={seed}"
    )
    t0 = time.perf_counter()
    res = run_repair_pipeline(
        adapter,
        manifest,
        ds_settings,
        run_id=run_id,
        app_settings=app_settings,
        repo=repo,
        split_parquet_overrides=ov,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0

    if res.findings:
        print("Findings:")
        for f in res.findings:
            grp = f" group={f.affected_group}" if f.affected_group else ""
            top_ev = ", ".join(f"{k}={v:.4f}" for k, v in list(f.evidence_numbers.items())[:3])
            print(f"  - {f.failure_type.value}{grp}: severity={f.severity:.3f} ({top_ev})")
    else:
        print("Findings: none detected.")

    if res.attempts:
        print(f"Repair attempts ({len(res.attempts)}, policy={res.chooser_used}):")
        for idx, a in enumerate(res.attempts, start=1):
            print(
                f"  - #{idx} {a.action_id} [{a.status.value}] "
                f"val_targeted_delta={a.val_targeted_delta:+.4f}, "
                f"val_overall_delta={a.val_overall_delta:+.4f}, reward={a.reward:+.4f}"
            )
    else:
        print("Repair attempts: 0")

    if res.verification_result is not None:
        v = res.verification_result
        verdict = "ACCEPTED (awaiting human approval)" if v.accepted else "REJECTED (original kept)"
        print(
            f"Verifier result (VAULT, read once): {verdict} | "
            f"vault_gain={v.targeted_gain:+.4f} "
            f"95% CI=[{v.confidence_interval.lower:+.4f}, {v.confidence_interval.upper:+.4f}] | "
            f"harm={v.harm_elsewhere:.4f} | reason={v.reason}"
        )
    else:
        print("Verifier result: not run (no candidate submitted).")

    print(f"Final status: {res.status.value} | stop_reason={res.stop_reason} | elapsed={elapsed:.2f}s")
    return res


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    args = _parse_args(argv)
    load_dotenv(override=False)

    with tempfile.TemporaryDirectory(prefix="modelmedic_demo_", ignore_cleanup_errors=True) as tmp:
        work_dir = Path(tmp)
        if args.temp_sqlite:
            db_path = work_dir / "demo.db"
            db_url = f"sqlite:///{db_path.as_posix()}"
            cfg = build_alembic_config(db_url)
            command.upgrade(cfg, "head")
            app_settings = AppSettings(
                data_dir=work_dir / "data",
                memory_limit_mb=512,
                mlflow_uri=f"sqlite:///{(work_dir / 'mlflow.db').as_posix()}",
                DATABASE_URL="mysql+pymysql://demo:demo@localhost:3306/modelmedic",
                llm_enabled=False,
                chooser_policy="fixed_playbook",
                chooser_max_attempts=3,
                repair_isolation="inproc",
                n_jobs=1,
            )
            eng = get_engine(db_url=db_url)
            db_mode = "temporary SQLite (--temp-sqlite)"
        else:
            base_settings = load_app_settings()
            app_settings = base_settings.model_copy(
                update={
                    "data_dir": work_dir / "data",
                    "mlflow_uri": f"sqlite:///{(work_dir / 'mlflow.db').as_posix()}",
                    "llm_enabled": False,
                    "chooser_policy": "fixed_playbook",
                    "chooser_max_attempts": 3,
                    "repair_isolation": "inproc",
                    "n_jobs": 1,
                }
            )
            eng = get_engine(db_url=app_settings.database_url.get_secret_value())
            db_mode = "DATABASE_URL (MySQL)"

        print(f"ModelMedic M2 Demo | DB backend: {db_mode} | LLM: disabled")
        base_id = int(time.time()) % 1_000_000 + 50_000
        try:
            with Session(eng) as session:
                repo = Repository(session)
                res1 = _run_case(
                    label="Example 1 — Accepted repair (one selected benchmark case)",
                    model_family="lightgbm",
                    injector_mode="uniform",
                    severity=0.40,
                    seed=444,
                    work_dir=work_dir,
                    app_settings=app_settings,
                    repo=repo,
                    run_id=base_id + 1,
                )
                accept_summary = _read_fixed_playbook_accept_rate()
                print(
                    f"  Note: Example 1 is ONE successful case; rebuilt benchmark fixed_playbook accept rate "
                    f"is {accept_summary}."
                )

                res2 = _run_case(
                    label="Example 2 — Safe refusal (no safe repair, original kept)",
                    model_family="logreg",
                    injector_mode="noisy_labels_asymmetric",
                    severity=0.20,
                    seed=45,
                    work_dir=work_dir,
                    app_settings=app_settings,
                    repo=repo,
                    run_id=base_id + 2,
                )
                session.commit()
        finally:
            eng.dispose()

    ok = (
        res1.status == PipelineStatus.ACCEPTED_AWAITING_APPROVAL
        and res2.status == PipelineStatus.NO_SAFE_REPAIR_ORIGINAL_KEPT
    )
    if not ok:
        print(
            f"\nUnexpected final statuses: case1={res1.status.value}, case2={res2.status.value}",
            file=sys.stderr,
        )
        return 1
    print("\nDemo finished cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
