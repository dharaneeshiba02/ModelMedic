"""CLI entry point to export Milestone 2 Markdown, CSV/Parquet, and PNG reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modelmedic.benchmark.report import export_benchmark_report, find_latest_benchmark_parquet


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Milestone 2 benchmark report & charts.")
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help=(
            "Path to G1 benchmark Parquet. Defaults to newest benchmark_runs_*.parquet in "
            "data/benchmarks/ (does not auto-select the earlier patched data/benchmark_runs_medium.parquet)."
        ),
    )
    parser.add_argument(
        "--scaling",
        type=Path,
        default=Path("data/benchmarks/scaling_results.parquet"),
        help="Path to G2 scaling Parquet (optional).",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("docs/reports/M2_benchmark_report.md"),
        help="Output Markdown report path.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    bench_path = args.benchmark if args.benchmark is not None else find_latest_benchmark_parquet()
    res = export_benchmark_report(
        benchmark_parquet_path=bench_path,
        scaling_parquet_path=args.scaling,
        markdown_path=args.out_md,
    )
    print(f"Benchmark input: {bench_path}")
    print(f"Markdown report: {res.markdown_path}")
    print(f"CSV/Parquet dir: {res.data_export_dir}")
    print(f"Charts:          {[str(p) for p in res.charts_generated]}")
    print(f"Scaling data:    {'included' if res.scaling_included else 'skipped (missing)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
