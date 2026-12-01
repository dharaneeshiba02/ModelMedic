"""Subgroup performance drop injector (modifies TRAIN only; VAL/VAULT/TEST stay clean)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.splits import to_public_manifest
from modelmedic.injectors.base import (
    load_public_split,
    validate_severity,
    write_split_override,
)
from modelmedic.types import (
    DatasetSettings,
    FailureType,
    InjectionGroundTruth,
    InjectionResult,
    SplitManifest,
    SplitName,
)


def inject_subgroup_drop(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
) -> InjectionResult:
    """Inject subgroup-specific label corruption into TRAIN only.

    VALIDATION, VAULT, and TEST remain completely untouched.
    """
    sev = validate_severity(severity)
    if not settings.sensitive_columns:
        raise ValueError("inject_subgroup_drop requires at least one sensitive_column in settings.")

    pub = to_public_manifest(manifest)
    train_df = load_public_split(pub, SplitName.TRAIN)
    sens_col = settings.sensitive_columns[0]
    target_col = settings.target_column

    rng = np.random.default_rng(seed)
    groups = sorted(train_df[sens_col].drop_nulls().unique().to_list(), key=str)
    if not groups:
        raise ValueError(f"Sensitive column '{sens_col}' has no non-null groups in TRAIN.")
    target_group = groups[int(rng.integers(0, len(groups)))]

    classes = sorted(train_df[target_col].unique().to_list(), key=str)
    if len(classes) < 2:
        raise ValueError("Target column must have at least 2 classes for subgroup drop injection.")

    pd_train = train_df.to_pandas()
    group_mask = (pd_train[sens_col] == target_group).to_numpy()
    group_positions = np.flatnonzero(group_mask)
    n_corrupt = max(1, round(sev * len(group_positions)))
    n_corrupt = min(n_corrupt, len(group_positions))

    chosen_pos = rng.choice(group_positions, size=n_corrupt, replace=False)
    chosen_pos.sort()

    y_vals = pd_train[target_col].to_numpy().copy()
    for idx in chosen_pos:
        cur = y_vals[idx]
        alt_classes = [c for c in classes if c != cur]
        y_vals[idx] = alt_classes[int(rng.integers(0, len(alt_classes)))]
    pd_train[target_col] = y_vals

    affected_row_ids = pd_train.iloc[chosen_pos][ROW_ID_COL].astype(int).tolist()
    corrupted_pl = pl.from_pandas(pd_train)
    out_path = write_split_override(corrupted_pl, out_dir, "train_subgroup_drop.parquet")

    details: dict[str, Any] = {
        "sensitive_column": sens_col,
        "affected_subgroup": target_group,
        "n_subgroup_train": len(group_positions),
        "n_corrupted": len(affected_row_ids),
        "actual_rate": round(len(affected_row_ids) / max(1, len(group_positions)), 6),
        "affected_row_ids": affected_row_ids,
    }
    gt = InjectionGroundTruth(
        failure_type=FailureType.SUBGROUP_DROP,
        severity=sev,
        seed=seed,
        affected_splits=[SplitName.TRAIN],
        details=details,
    )
    return InjectionResult(
        manifest=manifest,
        ground_truth=gt,
        split_parquet_overrides={SplitName.TRAIN: out_path},
    )
