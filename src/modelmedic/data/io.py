"""Lazy CSV/Parquet ingestion and validation using Polars and DuckDB."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from modelmedic.types import DatasetSettings, TaskType

ROW_ID_COL = "_mm_row_id"


class DataValidationError(ValueError):
    """Raised when an input dataset fails schema, target, or class-count validation."""


def _check_csv_duplicate_headers(csv_path: Path) -> list[str]:
    """Read only the first line of a CSV to detect duplicate column names."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise DataValidationError(f"CSV file is empty: {csv_path}") from exc
    seen: set[str] = set()
    dups: list[str] = []
    for col in headers:
        if col in seen and col not in dups:
            dups.append(col)
        seen.add(col)
    return dups


def open_dataset(parquet_path: Path) -> pl.LazyFrame:
    """Open a Parquet dataset lazily without loading it into memory."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")
    return pl.scan_parquet(parquet_path)


def validate_dataset(lf: pl.LazyFrame, settings: DatasetSettings) -> dict[str, Any]:
    """Validate target column, class count >= 2, and compute a lazy missing-value report."""
    schema = lf.collect_schema()
    all_cols = list(schema.names())
    data_cols = [c for c in all_cols if c != ROW_ID_COL]

    if settings.target_column not in data_cols:
        raise DataValidationError(
            f"Target column '{settings.target_column}' not found. Available: {data_cols}"
        )

    for sens_col in settings.sensitive_columns:
        if sens_col not in data_cols:
            raise DataValidationError(
                f"Sensitive column '{sens_col}' not found. Available: {data_cols}"
            )

    # Single streaming pass to count total rows and nulls per column
    exprs = [pl.len().alias("__total_rows__")] + [
        pl.col(c).null_count().alias(f"__null__{c}") for c in data_cols
    ]
    counts_row = lf.select(exprs).collect(engine="streaming").row(0, named=True)
    total_rows = int(counts_row["__total_rows__"])
    if total_rows == 0:
        raise DataValidationError("Dataset has 0 rows.")

    missing_report: dict[str, dict[str, float | int]] = {}
    for col in data_cols:
        null_count = int(counts_row[f"__null__{col}"])
        missing_report[col] = {
            "null_count": null_count,
            "null_pct": round((null_count / total_rows) * 100.0, 4),
        }

    class_counts: dict[str, int] = {}
    if settings.task_type == TaskType.CLASSIFICATION:
        vc_df = (
            lf.select(pl.col(settings.target_column))
            .drop_nulls()
            .group_by(settings.target_column)
            .len()
            .collect(engine="streaming")
        )
        for row in vc_df.iter_rows(named=True):
            class_counts[str(row[settings.target_column])] = int(row["len"])
        if len(class_counts) < 2:
            raise DataValidationError(
                f"Classification target '{settings.target_column}' must have at least 2 classes, "
                f"found {len(class_counts)}: {class_counts}"
            )

    return {
        "row_count": total_rows,
        "col_count": len(data_cols),
        "columns": data_cols,
        "missing_values": missing_report,
        "class_counts": class_counts,
    }


def ingest_to_parquet(
    input_path: Path,
    out_dir: Path,
    settings: DatasetSettings | None = None,
    chunk_size: int = 200_000,
) -> tuple[Path, dict[str, Any]]:
    """Convert CSV to Parquet once (streaming) or prepare Parquet with a deterministic row ID.

    Works out-of-core on datasets larger than RAM. If `settings` is provided, also validates
    the target column, class count >= 2, and produces a missing-value report.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = input_path.suffix.lower()
    parquet_path = out_dir / f"{input_path.stem}.parquet"

    if suffix == ".csv":
        dups = _check_csv_duplicate_headers(input_path)
        if dups:
            raise DataValidationError(f"Duplicate columns in CSV header: {dups}")
        # Stream CSV -> Parquet once without materializing in RAM
        if not parquet_path.exists():
            lf_csv = pl.scan_csv(input_path, infer_schema_length=10_000)
            lf_csv.with_row_index(ROW_ID_COL).sink_parquet(
                parquet_path,
                compression="zstd",
                row_group_size=chunk_size,
            )
    elif suffix == ".parquet":
        lf_pq = pl.scan_parquet(input_path)
        cols = list(lf_pq.collect_schema().names())
        if len(cols) != len(set(cols)):
            raise DataValidationError("Duplicate columns found in Parquet schema.")
        if ROW_ID_COL in cols and input_path.resolve() == parquet_path.resolve():
            pass
        elif ROW_ID_COL in cols:
            lf_pq.sink_parquet(parquet_path, compression="zstd", row_group_size=chunk_size)
        else:
            lf_pq.with_row_index(ROW_ID_COL).sink_parquet(
                parquet_path, compression="zstd", row_group_size=chunk_size
            )
    else:
        raise DataValidationError(f"Unsupported dataset format '{suffix}'. Use .csv or .parquet.")

    lf = open_dataset(parquet_path)
    if settings is not None:
        report = validate_dataset(lf, settings)
    else:
        schema = lf.collect_schema()
        data_cols = [c for c in schema.names() if c != ROW_ID_COL]
        # DuckDB out-of-core row count verification
        with duckdb.connect(":memory:") as con:
            sql_path = parquet_path.as_posix().replace("'", "''")
            count_row = con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{sql_path}')"
            ).fetchone()
            if count_row is None:
                raise DataValidationError(
                    f"Row-count query returned no rows for {parquet_path}."
                )
            row_count = int(count_row[0])
        report = {
            "row_count": row_count,
            "col_count": len(data_cols),
            "columns": data_cols,
            "missing_values": {},
            "class_counts": {},
        }

    return parquet_path, report
