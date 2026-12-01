"""Noisy labels injector (modifies TRAIN only; VAL/VAULT/TEST stay clean)."""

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


def inject_noisy_labels(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
) -> InjectionResult:
    """Flip `severity` fraction of labels in TRAIN only.

    VALIDATION, VAULT, and TEST remain completely untouched.
    """
    sev = validate_severity(severity)
    pub = to_public_manifest(manifest)
    train_df = load_public_split(pub, SplitName.TRAIN)
    target_col = settings.target_column

    classes = sorted(train_df[target_col].unique().to_list(), key=str)
    if len(classes) < 2:
        raise ValueError("Target column must have at least 2 classes for noisy label injection.")

    rng = np.random.default_rng(seed)
    pd_train = train_df.to_pandas()
    n_train = len(pd_train)
    n_corrupt = max(1, round(sev * n_train))
    n_corrupt = min(n_corrupt, n_train)

    chosen_pos = rng.choice(np.arange(n_train), size=n_corrupt, replace=False)
    chosen_pos.sort()

    y_vals = pd_train[target_col].to_numpy().copy()
    for idx in chosen_pos:
        cur = y_vals[idx]
        alt_classes = [c for c in classes if c != cur]
        y_vals[idx] = alt_classes[int(rng.integers(0, len(alt_classes)))]
    pd_train[target_col] = y_vals

    affected_row_ids = pd_train.iloc[chosen_pos][ROW_ID_COL].astype(int).tolist()
    corrupted_pl = pl.from_pandas(pd_train)
    out_path = write_split_override(corrupted_pl, out_dir, "train_noisy_labels.parquet")

    details: dict[str, Any] = {
        "target_column": target_col,
        "n_train": n_train,
        "n_corrupted": len(affected_row_ids),
        "actual_noise_rate": round(len(affected_row_ids) / max(1, n_train), 6),
        "affected_row_ids": affected_row_ids,
    }
    gt = InjectionGroundTruth(
        failure_type=FailureType.NOISY_LABELS,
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
