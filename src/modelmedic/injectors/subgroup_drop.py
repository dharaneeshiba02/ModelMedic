"""Subgroup performance drop injector (modifies TRAIN only; VAL/VAULT/TEST stay clean)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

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


def inject_subgroup_underrepresented(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
    *,
    target_group: Any | None = None,
    min_remaining: int = 5,
) -> InjectionResult:
    """Remove a seeded fraction of the target subgroup's rows from TRAIN only.

    Labels are left untouched; VALIDATION, VAULT, and TEST remain completely clean.
    Never reads VAULT rows when choosing the subgroup or rows to remove.
    """
    sev = validate_severity(severity)
    if not settings.sensitive_columns:
        raise ValueError(
            "inject_subgroup_underrepresented requires at least one sensitive_column in settings."
        )
    if min_remaining < 1:
        raise ValueError(f"min_remaining must be >= 1, got {min_remaining}.")

    pub = to_public_manifest(manifest)
    train_df = load_public_split(pub, SplitName.TRAIN)
    sens_col = settings.sensitive_columns[0]

    rng = np.random.default_rng(seed)
    groups = sorted(train_df[sens_col].drop_nulls().unique().to_list(), key=str)
    if not groups:
        raise ValueError(f"Sensitive column '{sens_col}' has no non-null groups in TRAIN.")

    if target_group is None:
        chosen_group = groups[int(rng.integers(0, len(groups)))]
    else:
        if target_group not in groups:
            raise ValueError(
                f"Target group {target_group!r} not found in TRAIN sensitive column '{sens_col}' ({groups})."
            )
        chosen_group = target_group

    pd_train = train_df.to_pandas()
    group_mask = (pd_train[sens_col] == chosen_group).to_numpy()
    group_positions = np.flatnonzero(group_mask)
    n_group = len(group_positions)
    if n_group <= 1:
        raise ValueError(
            f"Target group {chosen_group!r} only has {n_group} TRAIN row(s); cannot remove rows safely."
        )

    keep_floor = min(min_remaining, n_group - 1)
    max_removable = n_group - keep_floor
    n_remove = min(max_removable, max(1, round(sev * n_group)))

    remove_pos = rng.choice(group_positions, size=n_remove, replace=False)
    remove_pos.sort()
    keep_mask = np.ones(len(pd_train), dtype=bool)
    keep_mask[remove_pos] = False

    removed_row_ids = pd_train.iloc[remove_pos][ROW_ID_COL].astype(int).tolist()
    kept_pd = pd_train.iloc[keep_mask].reset_index(drop=True)
    kept_pl = pl.from_pandas(kept_pd)
    out_path = write_split_override(kept_pl, out_dir, "train_subgroup_underrepresented.parquet")

    details: dict[str, Any] = {
        "mode": "subgroup_underrepresented",
        "sensitive_column": sens_col,
        "affected_subgroup": chosen_group,
        "n_subgroup_train_before": n_group,
        "n_subgroup_train_after": n_group - len(removed_row_ids),
        "n_removed": len(removed_row_ids),
        "fraction_removed": round(len(removed_row_ids) / max(1, n_group), 6),
        "labels_modified": False,
        "removed_row_ids": removed_row_ids,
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


def inject_subgroup_drop(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
    *,
    mode: Literal["label_flip", "subgroup_underrepresented"] = "label_flip",
    target_group: Any | None = None,
) -> InjectionResult:
    """Inject a subgroup failure into TRAIN only (`label_flip` or `subgroup_underrepresented`).

    Note on `label_flip` rates above 0.5:
        Flipping more than 50% of labels inside a subgroup makes the labels in that group
        majority-wrong (`above 0.5: labels in the group are majority-wrong, not recoverable
        from the data`).

    VALIDATION, VAULT, and TEST remain completely untouched.
    """
    if mode == "subgroup_underrepresented":
        return inject_subgroup_underrepresented(
            manifest=manifest,
            settings=settings,
            severity=severity,
            seed=seed,
            out_dir=out_dir,
            target_group=target_group,
        )
    if mode != "label_flip":
        raise ValueError(
            f"Unsupported subgroup injector mode {mode!r}; expected 'label_flip' or 'subgroup_underrepresented'."
        )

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
    if target_group is None:
        chosen_group = groups[int(rng.integers(0, len(groups)))]
    else:
        if target_group not in groups:
            raise ValueError(
                f"Target group {target_group!r} not found in TRAIN sensitive column '{sens_col}' ({groups})."
            )
        chosen_group = target_group

    classes = sorted(train_df[target_col].unique().to_list(), key=str)
    if len(classes) < 2:
        raise ValueError("Target column must have at least 2 classes for subgroup drop injection.")

    pd_train = train_df.to_pandas()
    group_mask = (pd_train[sens_col] == chosen_group).to_numpy()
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
        "mode": "label_flip",
        "sensitive_column": sens_col,
        "affected_subgroup": chosen_group,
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
