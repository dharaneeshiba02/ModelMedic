"""Group G1 powered end-to-end benchmark runner and reporting utilities."""

from __future__ import annotations

from modelmedic.benchmark.outcome_classification import (
    classify_benchmark_outcome,
    summarize_clean_false_alarms_by_spec,
    summarize_outcome_causes,
)
from modelmedic.benchmark.report import (
    DEFAULT_BENCHMARK_PARQUET,
    BenchmarkReportResult,
    export_benchmark_report,
    find_latest_benchmark_parquet,
)
from modelmedic.benchmark.runner import (
    BenchmarkSummary,
    build_pinned_benchmark_settings,
    effective_settings_snapshot,
    run_benchmark_grid,
    summarize_benchmark_results,
)
from modelmedic.benchmark.scaling import ScalingSummary, run_scaling_benchmark

__all__ = [
    "DEFAULT_BENCHMARK_PARQUET",
    "BenchmarkReportResult",
    "BenchmarkSummary",
    "ScalingSummary",
    "build_pinned_benchmark_settings",
    "classify_benchmark_outcome",
    "effective_settings_snapshot",
    "export_benchmark_report",
    "find_latest_benchmark_parquet",
    "run_benchmark_grid",
    "run_scaling_benchmark",
    "summarize_benchmark_results",
    "summarize_clean_false_alarms_by_spec",
    "summarize_outcome_causes",
]
