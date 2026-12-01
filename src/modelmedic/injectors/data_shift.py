"""Covariate/data shift injector (TRAIN clean; same shift spec applied to VAL, VAULT, TEST)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.splits import (
    apply_vault_feature_transform,
    to_public_manifest,
)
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


def _compute_shift_spec_from_train(
    train_df: pl.DataFrame,
    settings: DatasetSettings,
    severity: float,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Choose shifted columns, directions, and magnitudes from TRAIN stats and seed only."""
    excluded = {ROW_ID_COL, settings.target_column, *settings.sensitive_columns}
    if settings.id_column:
        excluded.add(settings.id_column)

    numeric_cols = [
        col
        for col, dtype in train_df.schema.items()
        if col not in excluded and dtype.is_numeric()
    ]
    if not numeric_cols:
        raise ValueError("inject_data_shift requires at least one numeric feature column.")

    rng = np.random.default_rng(seed)
    n_shift = max(1, round(len(numeric_cols) * max(0.5, severity)))
    n_shift = min(n_shift, len(numeric_cols))
    chosen_cols = sorted(
        rng.choice(np.array(numeric_cols, dtype=object), size=n_shift, replace=False).tolist()
    )

    spec: dict[str, dict[str, float]] = {}
    for col in chosen_cols:
        col_std = train_df[col].std()
        std_val = float(col_std) if col_std is not None and float(col_std) > 0.0 else 1.0
        direction = 1.0 if int(rng.integers(0, 2)) == 1 else -1.0
        spec[col] = {
            "direction": direction,
            "offset": direction * severity * 2.0 * std_val,
            "scale": 1.0 + 0.25 * severity,
        }
    return spec


def _apply_shift_spec(df: pl.DataFrame, shift_spec: dict[str, dict[str, float]]) -> pl.DataFrame:
    """Apply a pre-computed feature shift spec without ever modifying labels."""
    exprs = [
        (pl.col(col) * params["scale"] + params["offset"]).alias(col)
        for col, params in shift_spec.items()
    ]
    return df.with_columns(exprs)


def inject_data_shift(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
    scenario_id: str | None = None,
) -> InjectionResult:
    """Apply an identical TRAIN-derived feature shift to VALIDATION, VAULT, and TEST.

    Per D-M1-03 (revised):
        - TRAIN stays completely clean and is used only to compute the shift spec.
        - VALIDATION, VAULT, and TEST all receive the exact same seeded shift spec.
        - No labels are ever changed.
        - This injector never receives or holds a vault capability token or sees vault rows;
          `splits.apply_vault_feature_transform` handles the vault transform internally
          under a `scenario_build:` ledger entry so the Verifier's read is unconsumed.
    """
    sev = validate_severity(severity)
    pub = to_public_manifest(manifest)
    train_df = load_public_split(pub, SplitName.TRAIN)
    shift_spec = _compute_shift_spec_from_train(train_df, settings, sev, seed)

    val_shifted = _apply_shift_spec(load_public_split(pub, SplitName.VALIDATION), shift_spec)
    test_shifted = _apply_shift_spec(load_public_split(pub, SplitName.TEST), shift_spec)

    val_path = write_split_override(val_shifted, out_dir, "validation_data_shift.parquet")
    test_path = write_split_override(test_shifted, out_dir, "test_data_shift.parquet")

    sc_id = scenario_id or f"s{seed}_{out_dir.name}"
    vault_split_name, vault_path = apply_vault_feature_transform(
        manifest=manifest,
        scenario_id=sc_id,
        transform_fn=lambda df: _apply_shift_spec(df, shift_spec),
        out_path=out_dir / "vault_data_shift.parquet",
    )

    overrides: dict[SplitName, Path] = {
        SplitName.VALIDATION: val_path,
        vault_split_name: vault_path,
        SplitName.TEST: test_path,
    }
    details: dict[str, Any] = {
        "shifted_columns": sorted(shift_spec.keys()),
        "shift_spec": shift_spec,
        "labels_modified": False,
    }
    gt = InjectionGroundTruth(
        failure_type=FailureType.DATA_SHIFT,
        severity=sev,
        seed=seed,
        affected_splits=[SplitName.VALIDATION, vault_split_name, SplitName.TEST],
        details=details,
    )
    return InjectionResult(
        manifest=manifest,
        ground_truth=gt,
        split_parquet_overrides=overrides,
    )
