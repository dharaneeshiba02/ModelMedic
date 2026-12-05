"""Pre-verification Critic: independent VALIDATION sanity checks before spending the single holdout read.

Notice this module has zero access to holdout splits or ledger code: it operates strictly on
public TRAIN (for numeric bin edges if needed) and VALIDATION splits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.repairs.base import compute_classification_metrics, resolve_feature_columns
from modelmedic.repairs.subgroup_repairs import _group_mask_from_key, _prepare_binned_sensitive_maps
from modelmedic.types import (
    DatasetSettings,
    Finding,
    PublicSplitManifest,
    RepairResult,
    RepairStatus,
    SplitManifest,
    SplitName,
)


class CriticReport(BaseModel):
    """Structured outcome of independent pre-verification sanity checks on VALIDATION."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    reason: str
    checks: dict[str, bool] = Field(default_factory=dict)
    recomputed_val_metrics: dict[str, float] = Field(default_factory=dict)
    metric_discrepancies: dict[str, float] = Field(default_factory=dict)


def _load_public_val_and_bins(
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    split_parquet_overrides: dict[SplitName, Path] | None,
    n_bins: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    overrides = split_parquet_overrides or {}
    for split_key in overrides:
        if split_key not in {SplitName.TRAIN, SplitName.VALIDATION}:
            # Allow callers passing full split override dicts during evaluation without touching non-public splits;
            # Critic strictly ignores anything other than TRAIN and VALIDATION.
            continue

    if SplitName.VALIDATION in overrides:
        val_lf = pl.scan_parquet(overrides[SplitName.VALIDATION])
    else:
        val_idx_lf = pl.scan_parquet(manifest.val_idx_path).select(ROW_ID_COL)
        val_lf = pl.scan_parquet(manifest.parquet_path).join(val_idx_lf, on=ROW_ID_COL, how="inner")
    val_df = val_lf.sort(ROW_ID_COL).collect(engine="streaming").to_pandas()

    has_numeric_sens = any(
        col in val_df.columns and pd.api.types.is_numeric_dtype(val_df[col])
        for col in settings.sensitive_columns
    )
    if has_numeric_sens:
        if SplitName.TRAIN in overrides:
            tr_lf = pl.scan_parquet(overrides[SplitName.TRAIN])
        else:
            tr_idx_lf = pl.scan_parquet(manifest.train_idx_path).select(ROW_ID_COL)
            tr_lf = pl.scan_parquet(manifest.parquet_path).join(tr_idx_lf, on=ROW_ID_COL, how="inner")
        tr_df = tr_lf.sort(ROW_ID_COL).collect(engine="streaming").to_pandas()
    else:
        tr_df = val_df

    _, val_binned = _prepare_binned_sensitive_maps(tr_df, val_df, settings.sensitive_columns, n_bins=n_bins)
    return val_df, val_binned


def run_critic_checks(
    original_adapter: ModelAdapter,
    candidate_adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    app_settings: AppSettings | None = None,
    *,
    repair_result: RepairResult | None = None,
    finding: Finding | None = None,
    target_group: str | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    metric_tolerance: float = 1e-3,
) -> CriticReport:
    """Independently verify candidate sanity & VALIDATION metrics before reading holdout data."""
    checks: dict[str, bool] = {}
    discrepancies: dict[str, float] = {}
    reasons: list[str] = []

    if repair_result is not None:
        status_ok = repair_result.status == RepairStatus.OK
        checks["repair_status_ok"] = status_ok
        if not status_ok:
            reasons.append(
                f"RepairResult status is '{repair_result.status.value}' (reason: {repair_result.reason or 'none'})."
            )

    not_same = candidate_adapter is not original_adapter
    checks["not_original_object"] = not_same
    if not not_same:
        reasons.append("Candidate adapter is the exact same Python object as original_adapter.")

    orig_classes = list(original_adapter.classes_)
    cand_classes = list(candidate_adapter.classes_)
    classes_ok = (len(orig_classes) == len(cand_classes)) and (set(orig_classes) == set(cand_classes)) and (
        orig_classes == cand_classes
    )
    checks["class_set_match"] = classes_ok
    if not classes_ok:
        reasons.append(f"Class set mismatch: original={orig_classes}, candidate={cand_classes}.")

    schema_ok = original_adapter.n_features == candidate_adapter.n_features
    if (
        original_adapter.feature_names is not None
        and candidate_adapter.feature_names is not None
        and list(original_adapter.feature_names) != list(candidate_adapter.feature_names)
    ):
        schema_ok = False
    checks["feature_schema_match"] = schema_ok
    if not schema_ok:
        reasons.append(
            f"Feature schema mismatch: original n_features={original_adapter.n_features} "
            f"names={original_adapter.feature_names}, candidate n_features={candidate_adapter.n_features} "
            f"names={candidate_adapter.feature_names}."
        )

    if reasons:
        return CriticReport(
            passed=False,
            reason="; ".join(reasons),
            checks=checks,
            recomputed_val_metrics={},
            metric_discrepancies=discrepancies,
        )

    n_bins = app_settings.detector_subgroup_n_bins if app_settings else 4
    val_df, val_binned = _load_public_val_and_bins(
        manifest=manifest,
        settings=settings,
        split_parquet_overrides=split_parquet_overrides,
        n_bins=n_bins,
    )
    if val_df.empty:
        return CriticReport(
            passed=False,
            reason="VALIDATION split is empty; cannot validate candidate.",
            checks={**checks, "val_non_empty": False},
        )

    orig_cols = resolve_feature_columns(list(val_df.columns), original_adapter, settings)
    cand_cols = resolve_feature_columns(list(val_df.columns), candidate_adapter, settings)
    missing_cols = [c for c in cand_cols if c not in val_df.columns]
    if missing_cols or orig_cols != cand_cols:
        checks["feature_columns_present"] = False
        return CriticReport(
            passed=False,
            reason=f"Feature column mismatch or missing columns in VALIDATION: {missing_cols or (orig_cols, cand_cols)}.",
            checks=checks,
        )
    checks["feature_columns_present"] = True

    try:
        orig_proba = np.asarray(original_adapter.predict_proba(val_df[orig_cols]), dtype=np.float64)
        cand_proba = np.asarray(candidate_adapter.predict_proba(val_df[cand_cols]), dtype=np.float64)
    except Exception as exc:
        checks["predict_proba_callable"] = False
        return CriticReport(
            passed=False,
            reason=f"Candidate predict_proba failed on VALIDATION ({type(exc).__name__}): {exc}",
            checks=checks,
        )
    checks["predict_proba_callable"] = True

    expected_shape = (len(val_df), len(orig_classes))
    shape_ok = orig_proba.shape == expected_shape and cand_proba.shape == expected_shape
    checks["predict_proba_shape"] = shape_ok
    if not shape_ok:
        reasons.append(f"predict_proba shape mismatch: expected {expected_shape}, got {cand_proba.shape}.")

    finite_ok = bool(np.all(np.isfinite(cand_proba)))
    checks["no_nan_or_inf"] = finite_ok
    if not finite_ok:
        reasons.append("Candidate predict_proba contains NaN or Inf values on VALIDATION.")

    if shape_ok and finite_ok:
        in_range = bool(np.all(cand_proba >= -1e-6) and np.all(cand_proba <= 1.0 + 1e-6))
        sums_to_one = np.allclose(np.sum(cand_proba, axis=1), 1.0, atol=1e-4)
        checks["proba_bounds"] = in_range
        checks["proba_rows_sum_to_one"] = sums_to_one
        if not in_range:
            reasons.append("Candidate predict_proba contains probabilities outside [0, 1].")
        if not sums_to_one:
            reasons.append("Candidate predict_proba rows do not sum to 1.0 within tolerance.")

    if reasons:
        return CriticReport(
            passed=False,
            reason="; ".join(reasons),
            checks=checks,
        )

    y_val = val_df[settings.target_column].to_numpy()
    orig_pred = original_adapter.classes_[np.argmax(orig_proba, axis=1)]
    cand_pred = candidate_adapter.classes_[np.argmax(cand_proba, axis=1)]

    b_ov_acc, b_ov_f1, b_ov_rec = compute_classification_metrics(y_val, orig_pred, orig_classes)
    c_ov_acc, c_ov_f1, c_ov_rec = compute_classification_metrics(y_val, cand_pred, orig_classes)

    recomputed: dict[str, float] = {
        "accuracy": round(c_ov_acc, 6),
        "macro_f1": round(c_ov_f1, 6),
        "macro_recall": round(c_ov_rec, 6),
        "baseline_accuracy": round(b_ov_acc, 6),
        "baseline_macro_f1": round(b_ov_f1, 6),
        "baseline_macro_recall": round(b_ov_rec, 6),
        "delta_accuracy": round(c_ov_acc - b_ov_acc, 6),
        "delta_macro_f1": round(c_ov_f1 - b_ov_f1, 6),
        "delta_macro_recall": round(c_ov_rec - b_ov_rec, 6),
        "n_val_rows": float(len(y_val)),
    }

    resolved_group = (
        target_group.strip()
        if target_group and target_group.strip()
        else (finding.affected_group if finding is not None and finding.affected_group else None)
    )
    if resolved_group:
        try:
            tg_mask = _group_mask_from_key(resolved_group, val_df, val_binned)
            if np.any(tg_mask):
                bt_acc, bt_f1, _ = compute_classification_metrics(y_val[tg_mask], orig_pred[tg_mask], orig_classes)
                ct_acc, ct_f1, _ = compute_classification_metrics(y_val[tg_mask], cand_pred[tg_mask], orig_classes)
                recomputed["target_accuracy"] = round(ct_acc, 6)
                recomputed["target_baseline_accuracy"] = round(bt_acc, 6)
                recomputed["target_delta_accuracy"] = round(ct_acc - bt_acc, 6)
                recomputed["target_macro_f1"] = round(ct_f1, 6)
                recomputed["target_val_size"] = float(int(np.sum(tg_mask)))
        except Exception:
            pass

    # Flag any discrepancy between independently recomputed VALIDATION metrics and RepairResult claims.
    metrics_match = True
    if repair_result is not None and repair_result.overall_val_metrics:
        for key in (
            "accuracy",
            "macro_f1",
            "macro_recall",
            "baseline_accuracy",
            "delta_accuracy",
        ):
            if key in repair_result.overall_val_metrics:
                claimed = float(repair_result.overall_val_metrics[key])
                actual = float(recomputed[key])
                diff = abs(claimed - actual)
                if diff > metric_tolerance:
                    discrepancies[f"overall.{key}"] = round(diff, 6)
                    metrics_match = False

    if (
        repair_result is not None
        and repair_result.target_val_metrics
        and "target_accuracy" in recomputed
    ):
        target_key_map = {
            "accuracy": "target_accuracy",
            "baseline_accuracy": "target_baseline_accuracy",
            "delta_accuracy": "target_delta_accuracy",
        }
        for claimed_k, actual_k in target_key_map.items():
            if claimed_k in repair_result.target_val_metrics:
                claimed = float(repair_result.target_val_metrics[claimed_k])
                actual = float(recomputed[actual_k])
                diff = abs(claimed - actual)
                if diff > metric_tolerance:
                    discrepancies[f"target.{claimed_k}"] = round(diff, 6)
                    metrics_match = False

    checks["validation_metrics_match"] = metrics_match
    if not metrics_match:
        reasons.append(f"RepairResult VALIDATION metrics mismatch recomputed values: {discrepancies}.")
        return CriticReport(
            passed=False,
            reason="; ".join(reasons),
            checks=checks,
            recomputed_val_metrics=recomputed,
            metric_discrepancies=discrepancies,
        )

    return CriticReport(
        passed=True,
        reason="All independent VALIDATION critic sanity checks passed.",
        checks=checks,
        recomputed_val_metrics=recomputed,
        metric_discrepancies={},
    )
