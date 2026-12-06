"""CLI entry point for Group G2 scaling benchmark (`run_scaling_benchmark`)."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from modelmedic.benchmark.scaling import run_scaling_benchmark
from modelmedic.data.settings_loader import AppSettings
from modelmedic.repairs.runner import redact_sensitive_text


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ModelMedic scaling benchmark (1k, 10k, 100k, optional 1M rows)."
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1_000, 10_000, 100_000],
        help="Row counts to benchmark (default: 1000 10000 100000).",
    )
    parser.add_argument(
        "--include-1m",
        action="store_true",
        help="Optional: append 1,000,000 rows to --sizes (not run by default).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timed repeats per size after an untimed warm-up pass (default: 3).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing scaling results (default: --resume).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/benchmarks"),
        help="Output directory (default: data/benchmarks).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    sizes = list(args.sizes)
    if args.include_1m and 1_000_000 not in sizes:
        sizes.append(1_000_000)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("data/benchmarks")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "scaling.log"

    stop_flag = False

    def _on_sigint(_signum: int, _frame: object) -> None:
        nonlocal stop_flag
        if not stop_flag:
            stop_flag = True
            msg = "[scaling] Ctrl+C received: finishing current size before exiting cleanly..."
            print(msg, flush=True)
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(msg + "\n")

    signal.signal(signal.SIGINT, _on_sigint)

    def _emit(line: str) -> None:
        safe = redact_sensitive_text(line)
        print(safe, flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(safe + "\n")

    settings = AppSettings(
        data_dir=Path("data"),
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://local:local@localhost:3306/modelmedic",
        repair_isolation="inproc",
    )
    summary = run_scaling_benchmark(
        sizes=sizes,
        repeats=int(args.repeats),
        warmup=True,
        out_parquet_path=out_dir / "scaling_results.parquet",
        work_dir=out_dir / ".scaling_work",
        app_settings=settings,
        resume=bool(args.resume),
        stop_requested=lambda: stop_flag,
        progress_callback=_emit,
        seed=42,
        verbose=True,
    )
    _emit("\n=== Scaling Summary (median [min, max] over repeats; warm-up excluded) ===")
    mi = summary.machine_info
    _emit(
        f"Machine: {mi.get('cpu')} | RAM={mi.get('ram_total_gb')}GB | "
        f"pre_run_cpu={mi.get('pre_run_cpu_percent')}% "
        f"(idle={mi.get('run_appeared_idle')})"
    )
    if not args.include_1m and 1_000_000 not in sizes:
        _emit("Note: 1,000,000 rows (--include-1m) was not run.")
    _emit(f"Results: {summary.results_parquet_path}")
    _emit(f"Metadata: {summary.summary_json_path}")
    _emit(f"Log:     {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
