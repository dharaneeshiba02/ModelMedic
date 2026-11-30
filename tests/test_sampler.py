"""Tests for A5: stratified sampling, rare-group preservation, chunk iteration, and VAULT refusal."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.sampler import iter_split_chunks, sample_split
from modelmedic.data.splits import VaultAccess, VaultAccessError, create_four_way_split
from modelmedic.types import DatasetSettings, SplitName, TaskType


def _make_imbalanced_dataset(tmp_path: Path, n_rows: int = 2000) -> tuple:
    rng = np.random.default_rng(7)
    groups = rng.choice(["majority", "rare"], size=n_rows, p=[0.96, 0.04])
    df = pl.DataFrame(
        {
            "f1": rng.normal(size=n_rows),
            "group": groups,
            "target": rng.choice([0, 1], size=n_rows, p=[0.7, 0.3]),
        }
    )
    raw_pq = tmp_path / "imbalanced.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=42)
    return manifest, settings


def test_sample_split_preserves_rare_subgroups_and_is_deterministic(tmp_path: Path) -> None:
    manifest, _ = _make_imbalanced_dataset(tmp_path, n_rows=2000)

    s1 = sample_split(
        manifest,
        SplitName.TRAIN,
        max_rows=200,
        stratify_col="group",
        min_group_count=20,
        seed=42,
    )
    s2 = sample_split(
        manifest,
        SplitName.TRAIN,
        max_rows=200,
        stratify_col="group",
        min_group_count=20,
        seed=42,
    )
    assert len(s1) <= 200
    assert (s1[ROW_ID_COL].values == s2[ROW_ID_COL].values).all()
    rare_count = int((s1["group"] == "rare").sum())
    assert rare_count >= 20


def test_sampler_and_chunk_iterator_refuse_vault_without_access(tmp_path: Path) -> None:
    manifest, _ = _make_imbalanced_dataset(tmp_path, n_rows=400)

    with pytest.raises(VaultAccessError):
        sample_split(manifest, SplitName.VAULT, max_rows=50)

    with pytest.raises(VaultAccessError):
        next(iter_split_chunks(manifest, SplitName.VAULT, chunk_size=50))

    token = VaultAccess()
    chunks = list(iter_split_chunks(manifest, SplitName.VAULT, chunk_size=15, vault_access=token, run_id="r1"))
    assert sum(c.height for c in chunks) == manifest.row_counts["vault"]
    assert len(token.audit_log) == 1


@pytest.mark.slow
def test_one_million_row_split_and_chunk_iterate(tmp_path: Path) -> None:
    """1M-row synthetic table is split and chunk-iterated without loading all into memory."""
    n_rows = 1_000_000
    rng = np.random.default_rng(11)
    df = pl.DataFrame(
        {
            ROW_ID_COL: np.arange(n_rows, dtype=np.uint32),
            "f1": rng.normal(size=n_rows).astype(np.float32),
            "target": rng.integers(0, 2, size=n_rows, dtype=np.int8),
        }
    )
    pq_path = tmp_path / "million_sampler.parquet"
    df.write_parquet(pq_path)
    del df

    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits_1m", seed=42)

    seen = 0
    chunk_count = 0
    for chunk in iter_split_chunks(manifest, SplitName.TRAIN, chunk_size=150_000):
        seen += chunk.height
        chunk_count += 1

    assert seen == manifest.row_counts["train"]
    assert chunk_count == 4  # 600_000 / 150_000
