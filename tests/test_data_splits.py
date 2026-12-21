"""Tests for A4: 4-way splits, determinism, class balance, VaultAccess, and 1M-row scale."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.splits import (
    TinyClassError,
    VaultAccess,
    VaultAccessError,
    VaultAlreadyUsedError,
    apply_vault_feature_transform,
    create_four_way_split,
    load_split_lazy,
    verify_split_integrity,
)
from modelmedic.types import DatasetSettings, SplitName, TaskType


def _make_synthetic_parquet(tmp_path: Path, n_rows: int = 1000) -> tuple[Path, DatasetSettings]:
    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "f1": rng.normal(size=n_rows),
            "f2": rng.uniform(size=n_rows),
            "group": rng.choice(["A", "B"], size=n_rows, p=[0.8, 0.2]),
            "target": rng.choice([0, 1], size=n_rows, p=[0.7, 0.3]),
        }
    )
    raw_pq = tmp_path / "raw.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)
    return pq_path, settings


def test_splits_deterministic_disjoint_and_balanced(tmp_path: Path) -> None:
    pq_path, settings = _make_synthetic_parquet(tmp_path, n_rows=1000)

    m1 = create_four_way_split(pq_path, settings, tmp_path / "s1", seed=42)
    m2 = create_four_way_split(pq_path, settings, tmp_path / "s2", seed=42)
    m3 = create_four_way_split(pq_path, settings, tmp_path / "s3", seed=99)

    assert m1.content_hash == m2.content_hash
    assert m1.content_hash != m3.content_hash
    assert sum(m1.row_counts.values()) == 1000
    assert m1.row_counts["train"] == 500
    assert m1.row_counts["vault"] == 200
    assert abs(m1.row_counts["validation"] - 150) <= 1
    assert abs(m1.row_counts["test"] - 150) <= 1
    assert verify_split_integrity(m1) is True

    # Verify class balance (~70% / 30%) preserved in every split
    for s_name, info in m1.splits.items():
        total = info.row_count
        frac_1 = info.class_counts["1"] / total
        assert 0.25 <= frac_1 <= 0.35, f"Class imbalance in {s_name}: {info.class_counts}"


def test_vault_access_rules_and_audit_log(tmp_path: Path) -> None:
    pq_path, settings = _make_synthetic_parquet(tmp_path, n_rows=400)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=42)

    # Reading VAULT without VaultAccess must fail
    with pytest.raises(VaultAccessError):
        load_split_lazy(manifest, SplitName.VAULT)

    # Authorized first read succeeds and records audit entry
    token = VaultAccess()
    vault_df = load_split_lazy(manifest, SplitName.VAULT, vault_access=token, run_id="run_001").collect()
    assert vault_df.height == manifest.row_counts["vault"]
    assert len(token.audit_log) == 1
    assert token.audit_log[0].run_id == "run_001"
    assert token.audit_log[0].row_count == manifest.row_counts["vault"]

    # Second VAULT read for the SAME run_id must raise VaultAlreadyUsedError
    with pytest.raises(VaultAlreadyUsedError):
        load_split_lazy(manifest, SplitName.VAULT, vault_access=token, run_id="run_001")

    # Different run_id is allowed once
    vault_df2 = load_split_lazy(manifest, SplitName.VAULT, vault_access=token, run_id="run_002").collect()
    assert vault_df2.height == manifest.row_counts["vault"]
    assert len(token.audit_log) == 2


def test_vault_transform_callback_only_receives_features_and_quoted_paths_work(
    tmp_path: Path,
) -> None:
    root = tmp_path / "quoted's path"
    root.mkdir()
    raw = root / "raw.parquet"
    pl.DataFrame(
        {
            "feature": np.arange(400, dtype=np.float64),
            "target": np.arange(400) % 2,
            "aux_label": np.arange(400) % 3,
        }
    ).write_parquet(raw)
    pq_path, _ = ingest_to_parquet(raw, root / "ingested", settings=None)
    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    manifest = create_four_way_split(pq_path, settings, root / "splits", seed=42)
    assert verify_split_integrity(manifest)

    seen_columns: list[str] = []
    selected_values: list[float] = []
    positions = [0, 2, 4]

    def select_features(features: pl.DataFrame) -> tuple[pl.DataFrame, list[int]]:
        seen_columns.extend(features.columns)
        selected_values.extend(features["feature"][positions].to_list())
        return features[positions].with_columns((pl.col("feature") + 1).alias("feature")), positions

    out_path = root / "vault_override.parquet"
    apply_vault_feature_transform(
        manifest,
        scenario_id="feature_only",
        target_column=settings.target_column,
        transform_fn=select_features,
        out_path=out_path,
    )
    vault = load_split_lazy(
        manifest,
        SplitName.VAULT,
        vault_access=VaultAccess(),
        run_id="feature_only_check",
    ).collect()
    result = pl.read_parquet(out_path)
    expected = (
        vault.filter(pl.col("feature").is_in(selected_values))
        .with_columns((pl.col("feature") + 1).alias("feature"))
        .sort(ROW_ID_COL)
    )
    assert seen_columns == ["feature"]
    assert result.equals(expected)
    assert result[ROW_ID_COL].to_list() == [2, 22, 30]


def test_tiny_class_raises_clear_error(tmp_path: Path) -> None:
    df = pl.DataFrame({"f1": [1.0] * 8, "target": [0] * 6 + [1, 1]})
    raw_pq = tmp_path / "tiny.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)

    with pytest.raises(TinyClassError, match="Class '1'"):
        create_four_way_split(pq_path, settings, tmp_path / "splits")


@pytest.mark.slow
def test_one_million_row_split_out_of_core(tmp_path: Path) -> None:
    """A 1M-row synthetic table is split and verified without loading all columns into RAM."""
    n_rows = 1_000_000
    rng = np.random.default_rng(123)
    df = pl.DataFrame(
        {
            ROW_ID_COL: np.arange(n_rows, dtype=np.uint32),
            "f1": rng.normal(size=n_rows).astype(np.float32),
            "f2": rng.normal(size=n_rows).astype(np.float32),
            "target": rng.integers(0, 2, size=n_rows, dtype=np.int8),
        }
    )
    pq_path = tmp_path / "million.parquet"
    df.write_parquet(pq_path)
    del df

    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits_1m", seed=42)
    assert sum(manifest.row_counts.values()) == n_rows
    assert verify_split_integrity(manifest) is True


def test_verify_split_integrity_raises_on_empty_query_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb

    pq_path, settings = _make_synthetic_parquet(tmp_path, n_rows=100)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits_none", seed=42)

    class _EmptyCursor:
        def fetchone(self) -> None:
            return None

    class _DataOnlyCon:
        def __init__(self, fail_on_first: bool) -> None:
            self.fail_on_first = fail_on_first
            self.calls = 0

        def __enter__(self) -> "_DataOnlyCon":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str) -> object:
            self.calls += 1
            if self.fail_on_first or self.calls > 1:
                return _EmptyCursor()

            class _OneRow:
                def fetchone(self) -> tuple[int]:
                    return (100,)

            return _OneRow()

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: _DataOnlyCon(fail_on_first=True))
    with pytest.raises(ValueError, match="returned no rows for"):
        verify_split_integrity(manifest)

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: _DataOnlyCon(fail_on_first=False))
    with pytest.raises(ValueError, match="returned no rows for split union"):
        verify_split_integrity(manifest)
