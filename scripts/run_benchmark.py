"""CLI entry point for running the Group G1 powered end-to-end benchmark."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

from modelmedic.benchmark.runner import (
    _BENCHMARK_DATASETS_WITH_10K,
    build_pinned_benchmark_settings,
    effective_settings_snapshot,
    run_benchmark_grid,
)
from modelmedic.repairs.runner import redact_sensitive_text


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the ModelMedic end-to-end benchmark with resume, chunking, and log capture."
    )
    parser.add_argument(
        "--size",
        choices=("small", "medium", "full"),
        default="medium",
        help="Benchmark size preset (default: medium).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing JSONL/Parquet results (default: --resume).",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=None,
        help="Stop cleanly after N newly completed scenarios.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/benchmarks"),
        help="Output directory for Parquet/JSONL/summary files (default: data/benchmarks).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for scenario generation and models (default: 42).",
    )
    parser.add_argument(
        "--include-10k",
        action="store_true",
        help="Opt-in: include extra >=10k dataset (synth_credit_tabular_10k) in a separate Parquet/work dir.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    seed = int(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("data/benchmarks")
    log_dir.mkdir(parents=True, exist_ok=True)
    seed_suffix = "" if seed == 42 else f"_s{seed}"
    extra_suffix = "_10k" if args.include_10k else ""
    log_path = log_dir / f"benchmark_{args.size}{seed_suffix}{extra_suffix}.log"
    out_parquet = out_dir / f"benchmark_runs_{args.size}{seed_suffix}{extra_suffix}.parquet"
    work_dir = out_dir / f".work_{args.size}_s{seed}{extra_suffix}"

    stop_flag = False

    def _on_sigint(_signum: int, _frame: object) -> None:
        nonlocal stop_flag
        if not stop_flag:
            stop_flag = True
            msg = "[benchmark] Ctrl+C received: finishing current scenario write, then exiting cleanly..."
            print(msg, flush=True)
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(msg + "\n")

    signal.signal(signal.SIGINT, _on_sigint)

    def _emit(line: str) -> None:
        safe = redact_sensitive_text(line)
        print(safe, flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(safe + "\n")

    settings = build_pinned_benchmark_settings(
        data_dir=Path("data"),
        mlflow_uri="sqlite:///mlflow.db",
        database_url="mysql+pymysql://local:local@localhost:3306/modelmedic",
        repair_isolation="inproc",
        chooser_grid_rows=400 if args.size == "small" else 20_000,
        chooser_max_attempts=3,
        verifier_bootstrap_resamples=100,
        random_seed=seed,
    )
    _emit(
        "[benchmark] effective_settings="
        + json.dumps(effective_settings_snapshot(settings, seed=seed), sort_keys=True)
    )

    offline_grid = Path("data/chooser_grid_medium.parquet") if args.size in ("medium", "full") else None
    summary = run_benchmark_grid(
        out_parquet_path=out_parquet,
        work_dir=work_dir,
        offline_grid_path=offline_grid,
        app_settings=settings,
        mode=args.size,
        datasets=_BENCHMARK_DATASETS_WITH_10K if args.include_10k else None,
        resume=bool(args.resume),
        chunk=args.chunk,
        stop_requested=lambda: stop_flag,
        progress_callback=_emit,
        ablation_min_expected_gains=(0.0, 0.01),
        seed=seed,
        verbose=True,
    )

    _emit("\n=== Final Results Summary ===")
    _emit(
        f"{'Policy':<16} {'N':>4} {'Acc':>4} {'Accept%':>8} {'FinalGain':>10} "
        f"{'Test+Prec':>10} {'TestGain':>9} {'CleanNeed':>10} {'Time(s)':>8}"
    )
    for row in summary.overall_table:
        _emit(
            f"{row['policy']:<16} {row['n_scenarios']:>4} {row['n_accepted']:>4} "
            f"{row['accept_rate']:>7.1%} {row['mean_final_gain']:>+10.4f} "
            f"{row['accepted_test_pos_share']:>9.1%} {row['accepted_mean_test_gain']:>+9.4f} "
            f"{row['clean_needless_repair_rate']:>9.1%} {row['mean_time_sec']:>8.2f}"
        )
    _emit(f"Results: {summary.results_parquet_path}")
    _emit(f"Summary: {summary.summary_json_path}")
    _emit(f"Log:     {log_path}")

    if stop_flag or args.chunk is not None:
        _emit(
            f"Resume anytime with: .venv\\Scripts\\python.exe scripts\\run_benchmark.py "
            f"--size {args.size} --resume --out {out_dir}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
