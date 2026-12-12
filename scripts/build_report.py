"""CLI entry point to export Milestone 2 Markdown, CSV/Parquet, README results, and PNG reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modelmedic.benchmark.report import (
    DEFAULT_BENCHMARK_PARQUET,
    DEFAULT_CALIBRATION_JSON,
    DEFAULT_SCALING_JSON,
    DEFAULT_SCALING_PARQUET,
    export_benchmark_report,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Milestone 2 benchmark report & charts.")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_BENCHMARK_PARQUET,
        help=(
            f"Path to G1 benchmark Parquet (default: {DEFAULT_BENCHMARK_PARQUET}; "
            "must exist and contain exactly 99 scenarios)."
        ),
    )
    parser.add_argument(
        "--scaling",
        type=Path,
        default=DEFAULT_SCALING_PARQUET,
        help="Path to G2 scaling Parquet (optional; falls back to committed docs/reports/data/scaling_results.json).",
    )
    parser.add_argument(
        "--scaling-json",
        type=Path,
        default=DEFAULT_SCALING_JSON,
        help="Path to committed scaling summary JSON fallback.",
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=DEFAULT_CALIBRATION_JSON,
        help="Path to committed D1/D2/E-c calibration studies JSON.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("docs/reports/M2_benchmark_report.md"),
        help="Output Markdown report path.",
    )
    parser.add_argument(
        "--outcomes-dir",
        type=Path,
        default=Path("docs/reports/data"),
        help="Directory for committed per-scenario outcomes CSV (g1_outcomes_<seed>.csv).",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=Path("README.md"),
        help="README file containing <!-- RESULTS:BEGIN --> ... <!-- RESULTS:END --> markers.",
    )
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Skip updating README.md.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    bench_path: Path = args.parquet
    if not bench_path.exists():
        raise FileNotFoundError(
            f"Benchmark Parquet not found: {bench_path}. Pass `--parquet <path>` explicitly."
        )
    res = export_benchmark_report(
        benchmark_parquet_path=bench_path,
        scaling_parquet_path=args.scaling,
        scaling_json_path=args.scaling_json,
        calibration_json_path=args.calibration_json,
        markdown_path=args.out_md,
        outcomes_csv_dir=args.outcomes_dir,
        readme_path=None if args.no_readme else args.readme,
        expected_scenario_count=99,
    )
    print(f"Benchmark input: {bench_path}")
    print(f"Markdown report: {res.markdown_path}")
    print(f"Outcomes CSV:    {res.outcomes_csv_path}")
    print(f"README updated:  {res.readme_updated}")
    print(f"CSV/Parquet dir: {res.data_export_dir}")
    print(f"Charts:          {[str(p) for p in res.charts_generated]}")
    print(f"Scaling data:    {'included' if res.scaling_included else 'skipped (missing)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
