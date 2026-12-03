"""Shared TRAIN/VALIDATION split-loading helpers for ModelMedic detectors.

Why VAULT and TEST isolation rules apply here:
    Detectors only evaluate TRAIN and VALIDATION splits through `PublicSplitManifest`.
    They never request `VaultAccess` and refuse VAULT or TEST reads and overrides so
    held-out splits cannot leak into detection, diagnosis, or repair selection.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.sampler import sample_split
from modelmedic.data.splits import to_public_manifest
from modelmedic.types import DatasetSettings, PublicSplitManifest, SplitManifest, SplitName


def ensure_public_manifest(manifest: SplitManifest | PublicSplitManifest) -> PublicSplitManifest:
    """Convert any SplitManifest to its VAULT-free PublicSplitManifest view."""
    if isinstance(manifest, SplitManifest):
        return to_public_manifest(manifest)
    return manifest


def validate_public_overrides(
    overrides: dict[SplitName, Path] | None,
    detector_name: str,
) -> dict[SplitName, Path]:
    """Allow overrides only for TRAIN or VALIDATION splits."""
    if not overrides:
        return {}
    forbidden = set(overrides.keys()) - {SplitName.TRAIN, SplitName.VALIDATION}
    if forbidden:
        raise ValueError(
            f"{detector_name} only accepts TRAIN or VALIDATION overrides, got {sorted(forbidden)}."
        )
    return overrides


def scan_public_split_lazy(
    pub: PublicSplitManifest,
    split_name: SplitName,
    overrides: dict[SplitName, Path],
    columns: Sequence[str] | None = None,
) -> pl.LazyFrame:
    """Lazily read TRAIN or VALIDATION only; refuses VAULT and TEST."""
    if split_name not in {SplitName.TRAIN, SplitName.VALIDATION}:
        raise ValueError(f"Detector may only read TRAIN or VALIDATION, got {split_name}.")

    if split_name in overrides:
        lf = pl.scan_parquet(overrides[split_name])
    else:
        idx_path = pub.train_idx_path if split_name == SplitName.TRAIN else pub.val_idx_path
        idx_lf = pl.scan_parquet(idx_path).select(ROW_ID_COL)
        lf = pl.scan_parquet(pub.parquet_path).join(idx_lf, on=ROW_ID_COL, how="inner")

    if columns is not None:
        lf = lf.select(list(dict.fromkeys(columns)))
    return lf


def resolve_feature_columns(
    schema_cols: Sequence[str],
    adapter: ModelAdapter,
    settings: DatasetSettings,
) -> list[str]:
    """Resolve feature column order expected by `adapter.predict_proba`."""
    if adapter.feature_names is not None:
        return list(adapter.feature_names)
    excluded = {ROW_ID_COL, settings.target_column}
    if settings.id_column:
        excluded.add(settings.id_column)
    cols = [c for c in schema_cols if c not in excluded]
    if len(cols) != adapter.n_features:
        no_sens = [c for c in cols if c not in set(settings.sensitive_columns)]
        if len(no_sens) == adapter.n_features:
            return no_sens
    return cols


def load_sampled_train_or_val(
    manifest: SplitManifest | PublicSplitManifest,
    split_name: SplitName,
    overrides: dict[SplitName, Path],
    stratify_col: str | None,
    max_rows: int,
    seed: int,
) -> tuple[pl.DataFrame, bool]:
    """Load TRAIN or VALIDATION capped at `max_rows` using `data.sampler` when available."""
    if split_name not in {SplitName.TRAIN, SplitName.VALIDATION}:
        raise ValueError(f"Detector may only read TRAIN or VALIDATION, got {split_name}.")

    if isinstance(manifest, SplitManifest) and split_name not in overrides:
        idx_rows = pl.scan_parquet(manifest.index_path_for(split_name)).select(pl.len()).collect().item()
        if int(idx_rows) > max_rows:
            pd_df = sample_split(
                manifest=manifest,
                split_name=split_name,
                max_rows=max_rows,
                stratify_col=stratify_col,
                seed=seed,
            )
            return pl.from_pandas(pd_df).sort(ROW_ID_COL), True
        lf = scan_public_split_lazy(to_public_manifest(manifest), split_name, overrides)
        return lf.sort(ROW_ID_COL).collect(engine="streaming"), False

    pub = ensure_public_manifest(manifest)
    lf = scan_public_split_lazy(pub, split_name, overrides)
    df = lf.sort(ROW_ID_COL).collect(engine="streaming")
    if df.height <= max_rows:
        return df, False

    rng = np.random.default_rng(seed)
    all_ids = df[ROW_ID_COL].to_numpy()
    if stratify_col and stratify_col in df.columns:
        chosen_parts: list[np.ndarray] = []
        grouped = df.select([ROW_ID_COL, stratify_col]).partition_by(
            stratify_col, as_dict=True, maintain_order=True
        )
        for _, grp in sorted(grouped.items(), key=lambda kv: str(kv[0])):
            grp_ids = grp[ROW_ID_COL].to_numpy()
            take = max(1, round(max_rows * len(grp_ids) / df.height))
            take = min(take, len(grp_ids))
            chosen_parts.append(rng.choice(grp_ids, size=take, replace=False))
        chosen = np.concatenate(chosen_parts)
        if len(chosen) > max_rows:
            chosen = rng.choice(chosen, size=max_rows, replace=False)
    else:
        chosen = rng.choice(all_ids, size=max_rows, replace=False)
    chosen.sort()
    sampled = df.filter(pl.col(ROW_ID_COL).is_in(chosen.tolist())).sort(ROW_ID_COL)
    return sampled, True
