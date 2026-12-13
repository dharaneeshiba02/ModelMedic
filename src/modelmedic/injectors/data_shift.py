"""Covariate/data shift injector (TRAIN clean; same shift spec applied to VAL, VAULT, TEST)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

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


def _compute_tilt_spec_from_train(
    train_df: pl.DataFrame,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    *,
    feature: str | None = None,
    beta: float | None = None,
    keep_fraction: float = 0.50,
) -> dict[str, Any]:
    """Choose exponential tilt parameters strictly from TRAIN feature statistics."""
    excluded = {ROW_ID_COL, settings.target_column, *settings.sensitive_columns}
    if settings.id_column:
        excluded.add(settings.id_column)

    numeric_cols = sorted(
        col
        for col, dtype in train_df.schema.items()
        if col not in excluded and dtype.is_numeric()
    )
    if not numeric_cols:
        raise ValueError("inject_data_shift_tilt requires at least one numeric feature column.")

    rng = np.random.default_rng(seed)
    if feature is not None:
        if feature not in numeric_cols:
            raise ValueError(
                f"Tilt feature '{feature}' not found in numeric feature columns {numeric_cols}."
            )
        chosen_col = feature
    else:
        chosen_col = numeric_cols[int(rng.integers(0, len(numeric_cols)))]

    col_series = train_df[chosen_col].drop_nulls().cast(pl.Float64)
    raw_mean = col_series.mean() if col_series.len() > 0 else None
    raw_std = col_series.std() if col_series.len() > 1 else None
    col_mean = float(raw_mean) if isinstance(raw_mean, (int, float)) and np.isfinite(raw_mean) else 0.0
    col_std = (
        float(raw_std)
        if isinstance(raw_std, (int, float)) and np.isfinite(raw_std) and raw_std > 1e-8
        else 1.0
    )

    if beta is not None:
        chosen_beta = float(beta)
    else:
        direction = 1.0 if int(rng.integers(0, 2)) == 1 else -1.0
        chosen_beta = round(direction * (0.75 + 2.25 * severity), 6)

    return {
        "feature": chosen_col,
        "beta": chosen_beta,
        "train_mean": col_mean,
        "train_std": col_std,
        "keep_fraction": float(keep_fraction),
        "seed": seed,
    }


def _apply_tilt_spec(
    df: pl.DataFrame,
    tilt_spec: dict[str, Any],
    split_salt: int,
) -> pl.DataFrame:
    """Subsample rows with probability proportional to exp(beta * standardized_feature)."""
    chosen_pos = _tilt_positions(df, tilt_spec, split_salt)
    selected = df[chosen_pos]
    return selected.sort(ROW_ID_COL) if ROW_ID_COL in selected.columns else selected


def _tilt_positions(
    features: pl.DataFrame,
    tilt_spec: dict[str, Any],
    split_salt: int,
) -> list[int]:
    """Choose tilted row positions using feature values only."""
    n_rows = features.height
    if n_rows <= 1:
        return list(range(n_rows))

    feat = str(tilt_spec["feature"])
    mean_val = float(tilt_spec["train_mean"])
    std_val = float(tilt_spec["train_std"])
    beta = float(tilt_spec["beta"])
    keep_frac = float(tilt_spec["keep_fraction"])
    base_seed = int(tilt_spec["seed"])

    vals = features[feat].to_numpy().astype(np.float64)
    standardized = np.where(np.isfinite(vals), (vals - mean_val) / std_val, 0.0)
    z_clipped = np.clip(standardized, -4.0, 4.0)
    logits = beta * z_clipped
    logits -= float(np.max(logits))
    weights = np.exp(logits)
    w_sum = float(np.sum(weights))
    probs = weights / w_sum if w_sum > 0.0 and np.isfinite(w_sum) else np.full(n_rows, 1.0 / n_rows)

    n_keep = max(1, min(n_rows, round(keep_frac * n_rows)))
    rng = np.random.default_rng(base_seed + split_salt)
    chosen_pos = rng.choice(n_rows, size=n_keep, replace=False, p=probs)
    return sorted(chosen_pos.tolist())


def inject_data_shift_tilt(
    manifest: SplitManifest,
    settings: DatasetSettings,
    severity: float,
    seed: int,
    out_dir: Path,
    *,
    scenario_id: str | None = None,
    feature: str | None = None,
    beta: float | None = None,
    keep_fraction: float | None = None,
    ledger_dir: Path | None = None,
) -> InjectionResult:
    """Apply feature-only exponential tilting subsampling to VALIDATION, VAULT, and TEST.

    TRAIN stays completely clean and is used alone to estimate standardization stats
    and select the tilted feature/beta. Labels are never altered and kept rows stay strictly
    within the original support. No vault rows are read to choose parameters.
    """
    sev = validate_severity(severity)
    resolved_keep = (
        float(keep_fraction)
        if keep_fraction is not None
        else round(max(0.25, 0.70 - 0.45 * sev), 4)
    )
    if not (0.0 < resolved_keep < 1.0):
        raise ValueError(f"keep_fraction must be in (0, 1), got {resolved_keep}.")

    pub = to_public_manifest(manifest)
    train_df = load_public_split(pub, SplitName.TRAIN)
    tilt_spec = _compute_tilt_spec_from_train(
        train_df,
        settings,
        sev,
        seed,
        feature=feature,
        beta=beta,
        keep_fraction=resolved_keep,
    )

    val_tilted = _apply_tilt_spec(load_public_split(pub, SplitName.VALIDATION), tilt_spec, split_salt=101)
    test_tilted = _apply_tilt_spec(load_public_split(pub, SplitName.TEST), tilt_spec, split_salt=303)

    val_path = write_split_override(val_tilted, out_dir, "validation_data_shift_tilt.parquet")
    test_path = write_split_override(test_tilted, out_dir, "test_data_shift_tilt.parquet")

    sc_id = scenario_id or f"tilt_s{seed}_{out_dir.name}"

    def _vault_tilt(features: pl.DataFrame) -> tuple[pl.DataFrame, list[int]]:
        positions = _tilt_positions(features, tilt_spec, split_salt=202)
        return features[positions], positions

    vault_split_name, vault_path = apply_vault_feature_transform(
        manifest=manifest,
        scenario_id=sc_id,
        target_column=settings.target_column,
        transform_fn=_vault_tilt,
        out_path=out_dir / "vault_data_shift_tilt.parquet",
        id_column=settings.id_column,
        sort_by_row_id=True,
        ledger_dir=ledger_dir,
    )

    overrides: dict[SplitName, Path] = {
        SplitName.VALIDATION: val_path,
        vault_split_name: vault_path,
        SplitName.TEST: test_path,
    }
    details: dict[str, Any] = {
        "mode": "data_shift_tilt",
        "feature": tilt_spec["feature"],
        "beta": tilt_spec["beta"],
        "seed": seed,
        "shifted_columns": [tilt_spec["feature"]],
        "tilt_spec": tilt_spec,
        "labels_modified": False,
        "n_val_kept": val_tilted.height,
        "n_test_kept": test_tilted.height,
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
    *,
    mode: Literal["mean_scale", "data_shift_tilt"] = "mean_scale",
    feature: str | None = None,
    beta: float | None = None,
    keep_fraction: float | None = None,
    ledger_dir: Path | None = None,
) -> InjectionResult:
    """Apply a TRAIN-derived feature shift (`mean_scale` or `data_shift_tilt`) to VAL, VAULT, and TEST.

    Per D-M1-03 (revised):
        - TRAIN stays completely clean and is used only to compute the shift spec.
        - VALIDATION, VAULT, and TEST all receive the exact same seeded shift spec.
        - No labels are ever changed.
        - This injector never receives or holds a vault capability token or sees vault rows;
          `splits.apply_vault_feature_transform` handles the vault transform internally
          under a `scenario_build:` ledger entry so the Verifier's read is unconsumed.
    """
    if mode == "data_shift_tilt":
        return inject_data_shift_tilt(
            manifest=manifest,
            settings=settings,
            severity=severity,
            seed=seed,
            out_dir=out_dir,
            scenario_id=scenario_id,
            feature=feature,
            beta=beta,
            keep_fraction=keep_fraction,
            ledger_dir=ledger_dir,
        )
    if mode != "mean_scale":
        raise ValueError(
            f"Unsupported data_shift mode {mode!r}; expected 'mean_scale' or 'data_shift_tilt'."
        )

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
        target_column=settings.target_column,
        transform_fn=lambda features: (
            _apply_shift_spec(features, shift_spec), list(range(features.height))
        ),
        out_path=out_dir / "vault_data_shift.parquet",
        id_column=settings.id_column,
        ledger_dir=ledger_dir,
    )

    overrides: dict[SplitName, Path] = {
        SplitName.VALIDATION: val_path,
        vault_split_name: vault_path,
        SplitName.TEST: test_path,
    }
    details: dict[str, Any] = {
        "mode": "mean_scale",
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
