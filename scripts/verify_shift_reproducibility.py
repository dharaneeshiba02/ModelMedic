"""Re-run data_shift_tilt scenarios (+ controls) in an isolated temp dir and compare to saved parquet.

Read-only with respect to data/, data/benchmarks/, and MySQL.
Run from repo root:
    .\\.venv\\Scripts\\python.exe scripts\\verify_shift_reproducibility.py --dry-run
    .\\.venv\\Scripts\\python.exe scripts\\verify_shift_reproducibility.py
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import polars as pl

from modelmedic.benchmark.runner import (
    _apply_scenario_injection,
    _fit_bench_adapter,
    build_pinned_benchmark_settings,
)
from modelmedic.chooser.baselines import FixedPlaybookBaseline
from modelmedic.chooser.grid import _make_grid_dataset
from modelmedic.data.splits import ROW_ID_COL, SplitName
from modelmedic.pipeline.run_loop import run_repair_pipeline
from modelmedic.types import PipelineResult

DEFAULT_PARQUET = Path("data/benchmarks/benchmark_runs_medium.parquet")
DEFAULT_CSV = Path("logs/shift_reproducibility.csv")
DEFAULT_LOG = Path("logs/shift_reproducibility.log")


def select_scenarios(
    df: pl.DataFrame,
    *,
    policy: str = "fixed_playbook",
    mean_scale_controls: int = 3,
    non_shift_controls: int = 3,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Select all data_shift_tilt rows plus mean_scale and non-shift control rows."""
    pol_df = df.filter(pl.col("policy") == policy).sort("scenario_id")
    tilt_rows = pol_df.filter(pl.col("failure_mode") == "data_shift_tilt").to_dicts()
    ms_rows = (
        pol_df.filter(pl.col("failure_mode") == "data_shift_mean_scale")
        .head(max(0, mean_scale_controls))
        .to_dicts()
    )
    other_rows: list[dict[str, Any]] = []
    if non_shift_controls > 0:
        for fam in ("noise", "subgroup", "clean"):
            if len(other_rows) >= non_shift_controls:
                break
            hit = pol_df.filter(pl.col("failure_family") == fam).head(1).to_dicts()
            other_rows.extend(hit)
    selected = [*tilt_rows, *ms_rows, *other_rows]
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected


def compare_result_row(
    saved: dict[str, Any],
    fresh: dict[str, Any],
    *,
    gain_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compare one saved benchmark row against a fresh isolated re-run."""
    saved_status = str(saved.get("final_status", ""))
    fresh_status = str(fresh.get("final_status", ""))
    saved_accepted = bool(saved.get("accepted", False))
    fresh_accepted = bool(fresh.get("accepted", False))
    saved_gain = float(saved.get("verifier_gain", 0.0) or 0.0)
    fresh_gain = float(fresh.get("verifier_gain", 0.0) or 0.0)
    gain_diff = fresh_gain - saved_gain
    status_match = saved_status == fresh_status
    accepted_match = saved_accepted == fresh_accepted
    gain_match = math.isclose(saved_gain, fresh_gain, abs_tol=gain_tol)
    exact_match = status_match and accepted_match and gain_match

    return {
        "scenario_id": saved["scenario_id"],
        "failure_family": saved.get("failure_family", ""),
        "failure_mode": saved.get("failure_mode", ""),
        "model_family": saved.get("model_family", ""),
        "dataset_name": saved.get("dataset_name", ""),
        "severity": saved.get("severity", 0.0),
        "seed": saved.get("seed", 0),
        "saved_status": saved_status,
        "fresh_status": fresh_status,
        "saved_accepted": saved_accepted,
        "fresh_accepted": fresh_accepted,
        "saved_gain": round(saved_gain, 6),
        "fresh_gain": round(fresh_gain, 6),
        "gain_diff": round(gain_diff, 6),
        "fresh_ci_lower": fresh.get("ci_lower"),
        "fresh_ci_upper": fresh.get("ci_upper"),
        "status_match": status_match,
        "accepted_match": accepted_match,
        "exact_match": exact_match,
        "fresh_time_sec": round(float(fresh.get("time_sec", 0.0) or 0.0), 3),
    }


def summarize_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate exact matches, status/accepted changes, and largest gain difference."""
    n = len(rows)
    exact = sum(1 for r in rows if r["exact_match"])
    status_changed = sum(1 for r in rows if not r["status_match"])
    accepted_changed = sum(1 for r in rows if not r["accepted_match"])
    max_abs_gain_diff = max((abs(float(r["gain_diff"])) for r in rows), default=0.0)
    return {
        "total": n,
        "exact_matches": exact,
        "status_changed": status_changed,
        "accepted_changed": accepted_changed,
        "max_abs_gain_diff": round(max_abs_gain_diff, 6),
    }


def _run_one_isolated(row: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    sc_id = str(row["scenario_id"])
    ds_name = str(row["dataset_name"])
    model_family = str(row["model_family"])
    mode_name = str(row["failure_mode"])
    severity = float(row["severity"])
    sc_seed = int(row["seed"])

    app_settings = build_pinned_benchmark_settings(
        data_dir=work_dir,
        mlflow_uri=f"sqlite:///{(work_dir / 'mlflow.db').as_posix()}",
        random_seed=42,
    )
    manifest, ds_settings = _make_grid_dataset(
        ds_name,
        sc_seed,
        work_dir / "datasets",
        target_rows=app_settings.chooser_grid_rows,
        ratios=app_settings.split_ratios,
    )
    overrides = _apply_scenario_injection(
        manifest,
        ds_settings,
        mode_name,
        severity,
        sc_seed,
        work_dir / "injections" / sc_id,
        ledger_dir=work_dir,
    )
    if SplitName.TRAIN in overrides:
        train_df = pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
    else:
        train_df = (
            pl.scan_parquet(manifest.parquet_path)
            .join(pl.scan_parquet(manifest.train_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect(engine="streaming")
            .to_pandas()
        )
    adapter = _fit_bench_adapter(
        model_family,
        train_df,
        ds_settings,
        seed=sc_seed,
        n_jobs=app_settings.n_jobs,
        fast_mode=False,
    )
    res: PipelineResult = run_repair_pipeline(
        adapter,
        manifest,
        ds_settings,
        app_settings=app_settings,
        run_id=f"repro:{sc_id}",
        chooser=FixedPlaybookBaseline(),
        split_parquet_overrides=overrides,
        seed=sc_seed,
    )
    vr = res.verification_result
    return {
        "final_status": res.status.value,
        "accepted": vr.accepted if vr is not None else False,
        "verifier_gain": float(vr.targeted_gain) if vr is not None else 0.0,
        "ci_lower": round(float(vr.confidence_interval.lower), 6) if vr is not None else None,
        "ci_upper": round(float(vr.confidence_interval.upper), 6) if vr is not None else None,
        "time_sec": time.perf_counter() - t0,
    }


def _make_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        fh.write(msg + "\n")
        fh.flush()

    return log, fh


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify data_shift_tilt reproducibility.")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mean-scale-controls", type=int, default=3)
    parser.add_argument("--non-shift-controls", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.parquet.exists():
        print(f"ERROR: Parquet not found: {args.parquet}", file=sys.stderr)
        return 1

    log, fh = _make_logger(args.log)
    try:
        df = pl.read_parquet(args.parquet)
        selected = select_scenarios(
            df,
            mean_scale_controls=args.mean_scale_controls,
            non_shift_controls=args.non_shift_controls,
            limit=args.limit,
        )
        est_sec = sum(float(r.get("time_sec", 0.0) or 0.0) for r in selected)
        log(f"Selected {len(selected)} scenario(s) from {args.parquet} (estimated ~{est_sec:.1f}s):")
        for i, row in enumerate(selected, 1):
            log(
                f"  [{i}/{len(selected)}] {row['scenario_id']} "
                f"(mode={row['failure_mode']}, saved={row['final_status']}, "
                f"accepted={row['accepted']}, gain={float(row['verifier_gain']):.6f}, "
                f"saved_time={float(row.get('time_sec', 0.0) or 0.0):.1f}s)"
            )
        if args.dry_run:
            log("Dry run complete; no scenarios executed.")
            return 0

        comparisons: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="mm_shift_repro_", ignore_cleanup_errors=True) as tmp:
            work_dir = Path(tmp)
            for i, row in enumerate(selected, 1):
                log(f"[{i}/{len(selected)}] Running {row['scenario_id']} ...")
                fresh = _run_one_isolated(row, work_dir / f"sc_{i}")
                comp = compare_result_row(row, fresh)
                comparisons.append(comp)
                log(
                    f"  -> exact={comp['exact_match']} "
                    f"status={comp['saved_status']}->{comp['fresh_status']} "
                    f"accepted={comp['saved_accepted']}->{comp['fresh_accepted']} "
                    f"gain={comp['saved_gain']:+.6f}->{comp['fresh_gain']:+.6f} "
                    f"(diff={comp['gain_diff']:+.6f}) [{comp['fresh_time_sec']:.2f}s]"
                )

            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            if comparisons:
                with args.out_csv.open("w", encoding="utf-8", newline="") as cf:
                    writer = csv.DictWriter(cf, fieldnames=list(comparisons[0].keys()))
                    writer.writeheader()
                    writer.writerows(comparisons)
            summary = summarize_comparisons(comparisons)
            log(f"Wrote {args.out_csv}")
            log(
                "SUMMARY: "
                f"total={summary['total']}, "
                f"exact_matches={summary['exact_matches']}, "
                f"status_changed={summary['status_changed']}, "
                f"accepted_changed={summary['accepted_changed']}, "
                f"max_abs_gain_diff={summary['max_abs_gain_diff']:.6f}"
            )
        return 0
    finally:
        fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
