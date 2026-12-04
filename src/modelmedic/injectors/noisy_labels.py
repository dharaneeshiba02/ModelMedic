"""Noisy labels injector (modifies TRAIN only; VAL/VAULT/TEST stay clean)."""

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


def inject_noisy_labels_asymmetric(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
    *,
    source_class: Any | None = None,
    target_class: Any | None = None,
) -> InjectionResult:
    """Flip labels from a chosen source class to a chosen target class with probability `p = severity`.

    Modifies TRAIN only; VALIDATION, VAULT, and TEST remain completely untouched.
    Never reads VAULT rows when choosing the class pair or flipped rows.
    """
    p = validate_severity(severity)
    pub = to_public_manifest(manifest)
    train_df = load_public_split(pub, SplitName.TRAIN)
    target_col = settings.target_column

    classes = sorted(train_df[target_col].unique().to_list(), key=str)
    if len(classes) < 2:
        raise ValueError("Target column must have at least 2 classes for asymmetric label noise.")

    rng = np.random.default_rng(seed)
    if source_class is None:
        src_idx = int(rng.integers(0, len(classes)))
        chosen_src = classes[src_idx]
    else:
        if source_class not in classes:
            raise ValueError(f"source_class {source_class!r} not in TRAIN classes {classes}.")
        chosen_src = source_class

    if target_class is None:
        alt_classes = [c for c in classes if c != chosen_src]
        chosen_tgt = alt_classes[int(rng.integers(0, len(alt_classes)))]
    else:
        if target_class not in classes or target_class == chosen_src:
            raise ValueError(
                f"target_class {target_class!r} must be a different class in TRAIN {classes}."
            )
        chosen_tgt = target_class

    pd_train = train_df.to_pandas()
    n_train = len(pd_train)
    src_mask = (pd_train[target_col] == chosen_src).to_numpy()
    src_positions = np.flatnonzero(src_mask)
    if len(src_positions) == 0:
        raise ValueError(f"source_class {chosen_src!r} has 0 rows in TRAIN.")

    flip_draws = rng.random(len(src_positions)) < p
    if not np.any(flip_draws):
        # Guarantee at least 1 flip when p > 0 on small test datasets unless p == 0 (invalid)
        flip_draws[int(rng.integers(0, len(src_positions)))] = True
    chosen_pos = src_positions[flip_draws]
    chosen_pos.sort()

    y_vals = pd_train[target_col].to_numpy().copy()
    y_vals[chosen_pos] = chosen_tgt
    pd_train[target_col] = y_vals

    affected_row_ids = pd_train.iloc[chosen_pos][ROW_ID_COL].astype(int).tolist()
    corrupted_pl = pl.from_pandas(pd_train)
    out_path = write_split_override(corrupted_pl, out_dir, "train_noisy_labels_asymmetric.parquet")

    details: dict[str, Any] = {
        "mode": "noisy_labels_asymmetric",
        "target_column": target_col,
        "source_class": chosen_src,
        "target_class": chosen_tgt,
        "class_pair": [chosen_src, chosen_tgt],
        "p": p,
        "n_train": n_train,
        "n_source_rows": len(src_positions),
        "n_corrupted": len(affected_row_ids),
        "actual_source_flip_rate": round(len(affected_row_ids) / max(1, len(src_positions)), 6),
        "actual_noise_rate": round(len(affected_row_ids) / max(1, n_train), 6),
        "affected_row_ids": affected_row_ids,
    }
    gt = InjectionGroundTruth(
        failure_type=FailureType.NOISY_LABELS,
        severity=p,
        seed=seed,
        affected_splits=[SplitName.TRAIN],
        details=details,
    )
    return InjectionResult(
        manifest=manifest,
        ground_truth=gt,
        split_parquet_overrides={SplitName.TRAIN: out_path},
    )


def inject_noisy_labels(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
    *,
    mode: Literal["uniform", "noisy_labels_asymmetric"] = "uniform",
    source_class: Any | None = None,
    target_class: Any | None = None,
) -> InjectionResult:
    """Flip labels in TRAIN only (`uniform` or `noisy_labels_asymmetric`).

    VALIDATION, VAULT, and TEST remain completely untouched.
    """
    if mode == "noisy_labels_asymmetric":
        return inject_noisy_labels_asymmetric(
            manifest=manifest,
            settings=settings,
            severity=severity,
            seed=seed,
            out_dir=out_dir,
            source_class=source_class,
            target_class=target_class,
        )
    if mode != "uniform":
        raise ValueError(
            f"Unsupported noisy_labels mode {mode!r}; expected 'uniform' or 'noisy_labels_asymmetric'."
        )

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
        "mode": "uniform",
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
