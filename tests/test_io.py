"""Tests for A3: data/io.py."""

from pathlib import Path

import polars as pl
import pytest

from modelmedic.data.io import DataValidationError, ingest_to_parquet, open_dataset
from modelmedic.types import DatasetSettings, TaskType


def test_ingest_csv_to_parquet_once_and_missing_report(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "f1,f2,group,target\n"
        "1.0,10,A,0\n"
        "2.0,,B,1\n"
        ",30,A,0\n"
        "4.0,40,B,1\n",
        encoding="utf-8",
    )
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    out_dir = tmp_path / "out"
    pq_path, report = ingest_to_parquet(csv_path, out_dir, settings=settings)

    assert pq_path.exists()
    assert report["row_count"] == 4
    assert report["col_count"] == 4
    assert report["missing_values"]["f1"]["null_count"] == 1
    assert report["missing_values"]["f2"]["null_count"] == 1
    assert report["class_counts"] == {"0": 2, "1": 2}

    # Second call reuses existing Parquet without failing
    pq_path2, report2 = ingest_to_parquet(csv_path, out_dir, settings=settings)
    assert pq_path2 == pq_path
    assert report2["row_count"] == 4

    lf = open_dataset(pq_path)
    assert "_mm_row_id" in lf.collect_schema().names()


def test_ingest_rejects_duplicate_columns_and_single_class(tmp_path: Path) -> None:
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("a,a,target\n1,2,0\n3,4,1\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="Duplicate"):
        ingest_to_parquet(dup_csv, tmp_path / "out1")

    one_class_csv = tmp_path / "one_class.csv"
    one_class_csv.write_text("a,target\n1,0\n2,0\n3,0\n", encoding="utf-8")
    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    with pytest.raises(DataValidationError, match="at least 2 classes"):
        ingest_to_parquet(one_class_csv, tmp_path / "out2", settings=settings)


def test_ingest_missing_target_column(tmp_path: Path) -> None:
    pq = tmp_path / "tiny.parquet"
    pl.DataFrame({"x": [1, 2], "y": [0, 1]}).write_parquet(pq)
    settings = DatasetSettings(target_column="missing_col", task_type=TaskType.CLASSIFICATION)
    with pytest.raises(DataValidationError, match="missing_col"):
        ingest_to_parquet(pq, tmp_path / "out3", settings=settings)


def test_ingest_raises_if_duckdb_row_count_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb

    pq = tmp_path / "tiny.parquet"
    pl.DataFrame({"x": [1, 2], "y": [0, 1]}).write_parquet(pq)

    class _FakeCursor:
        def fetchone(self) -> None:
            return None

    class _FakeCon:
        def __enter__(self) -> "_FakeCon":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str) -> _FakeCursor:
            return _FakeCursor()

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: _FakeCon())
    with pytest.raises(DataValidationError, match="returned no rows"):
        ingest_to_parquet(pq, tmp_path / "out_none")
