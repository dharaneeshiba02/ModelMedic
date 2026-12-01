"""Shared helpers for deterministic, vault-safe failure injectors."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from modelmedic.data.io import ROW_ID_COL
from modelmedic.types import PublicSplitManifest, SplitName


def validate_severity(severity: float) -> float:
    """Validate that injection severity is in (0.0, 1.0]."""
    if not (0.0 < severity <= 1.0):
        raise ValueError(f"Severity must be in (0.0, 1.0], got {severity}.")
    return float(severity)


def load_public_split(public_manifest: PublicSplitManifest, split_name: SplitName) -> pl.DataFrame:
    """Load a non-VAULT split (TRAIN, VALIDATION, or TEST) using PublicSplitManifest."""
    mapping = {
        SplitName.TRAIN: public_manifest.train_idx_path,
        SplitName.VALIDATION: public_manifest.val_idx_path,
        SplitName.TEST: public_manifest.test_idx_path,
    }
    if split_name not in mapping:
        raise ValueError(f"Public split loader only supports train/validation/test, got {split_name}.")
    idx_lf = pl.scan_parquet(mapping[split_name])
    data_lf = pl.scan_parquet(public_manifest.parquet_path)
    return data_lf.join(idx_lf, on=ROW_ID_COL, how="inner").sort(ROW_ID_COL).collect(engine="streaming")


def write_split_override(df: pl.DataFrame, out_dir: Path, filename: str) -> Path:
    """Persist a modified split DataFrame to `out_dir/filename` without mutating the base Parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.write_parquet(out_path)
    return out_path
