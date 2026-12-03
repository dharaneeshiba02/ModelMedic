"""Validation error concentration diagnostics (class, slice, and confidence bins).

Why vault and test isolation rules apply here:
    Diagnostics inspect only sampled VALIDATION (and optionally TRAIN) rows via
    `PublicSplitManifest`. They never touch vault or test splits.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from modelmedic.types import ConfidenceInterval, DatasetSettings


class SliceErrorSummary(BaseModel):
    """Error concentration summary for one slice (class, group, or confidence bin)."""

    model_config = ConfigDict(frozen=True)

    slice_name: str
    slice_size: int = Field(ge=0)
    n_errors: int = Field(ge=0)
    error_rate: float = Field(ge=0.0, le=1.0)
    confidence_interval: ConfidenceInterval
    share_of_total_errors: float = Field(ge=0.0, le=1.0)


class ErrorDiagnosticsResult(BaseModel):
    """Structured breakdown of where model validation errors concentrate."""

    model_config = ConfigDict(frozen=True)

    n_val_rows: int = Field(ge=1)
    n_errors: int = Field(ge=0)
    overall_error_rate: float = Field(ge=0.0, le=1.0)
    mean_error_confidence: float = Field(ge=0.0, le=1.0)
    confident_error_fraction: float = Field(ge=0.0, le=1.0)
    error_confidence_profile: Literal["none", "confident", "uncertain", "mixed"]
    class_confusion: dict[str, int] = Field(default_factory=dict)
    class_errors: dict[str, SliceErrorSummary] = Field(default_factory=dict)
    slice_errors: dict[str, SliceErrorSummary] = Field(default_factory=dict)
    confidence_bins: dict[str, SliceErrorSummary] = Field(default_factory=dict)
    top_error_slices: tuple[str, ...] = ()


def _bootstrap_error_rate_ci(
    errors: np.ndarray,
    n_resamples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> ConfidenceInterval:
    n = len(errors)
    if n == 0:
        return ConfidenceInterval(lower=0.0, upper=0.0, level=confidence_level)
    rate = float(np.mean(errors))
    boot = rng.binomial(n, rate, size=n_resamples) / float(n)
    alpha = 1.0 - confidence_level
    low = min(rate, float(np.quantile(boot, alpha / 2.0)))
    high = max(rate, float(np.quantile(boot, 1.0 - alpha / 2.0)))
    return ConfidenceInterval(lower=max(0.0, low), upper=min(1.0, high), level=confidence_level)


def _summarize_mask(
    name: str,
    mask: np.ndarray,
    is_error: np.ndarray,
    total_errors: int,
    n_resamples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> SliceErrorSummary:
    size = int(np.sum(mask))
    if size == 0:
        ci = ConfidenceInterval(lower=0.0, upper=0.0, level=confidence_level)
        return SliceErrorSummary(
            slice_name=name,
            slice_size=0,
            n_errors=0,
            error_rate=0.0,
            confidence_interval=ci,
            share_of_total_errors=0.0,
        )
    sub_err = is_error[mask]
    n_err = int(np.sum(sub_err))
    err_rate = float(n_err / size)
    ci = _bootstrap_error_rate_ci(sub_err, n_resamples, confidence_level, rng)
    share = float(n_err / total_errors) if total_errors > 0 else 0.0
    return SliceErrorSummary(
        slice_name=name,
        slice_size=size,
        n_errors=n_err,
        error_rate=round(err_rate, 6),
        confidence_interval=ci,
        share_of_total_errors=round(share, 6),
    )


def run_error_diagnostics(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    settings: DatasetSettings,
    *,
    slice_columns: Sequence[str] = (),
    confident_threshold: float = 0.75,
    bootstrap_resamples: int = 200,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> ErrorDiagnosticsResult:
    """Analyze where VALIDATION errors concentrate by class, slices, and confidence."""
    n_rows = len(y_true)
    if n_rows == 0:
        raise ValueError("Validation dataframe is empty; cannot compute error diagnostics.")

    is_error = (y_true != y_pred).astype(np.float64)
    total_errors = int(np.sum(is_error))
    overall_err_rate = float(total_errors / n_rows)
    max_conf = np.max(proba, axis=1)

    if total_errors > 0:
        err_conf = max_conf[is_error == 1.0]
        mean_err_conf = float(np.mean(err_conf))
        confident_frac = float(np.mean(err_conf >= confident_threshold))
        if confident_frac >= 0.50 or mean_err_conf >= confident_threshold:
            profile: Literal["none", "confident", "uncertain", "mixed"] = "confident"
        elif mean_err_conf < 0.65:
            profile = "uncertain"
        else:
            profile = "mixed"
    else:
        mean_err_conf = 0.0
        confident_frac = 0.0
        profile = "none"

    rng = np.random.default_rng(seed)

    # 1. Confusion summary for misclassified pairs + per-class error summary
    confusion: dict[str, int] = {}
    for yt, yp in zip(y_true.tolist(), y_pred.tolist(), strict=True):
        if yt != yp:
            pair = f"{yt}->{yp}"
            confusion[pair] = confusion.get(pair, 0) + 1
    confusion = dict(sorted(confusion.items(), key=lambda kv: (-kv[1], kv[0])))

    class_errors: dict[str, SliceErrorSummary] = {}
    for cls_val in sorted(set(y_true.tolist()), key=str):
        cls_key = f"{settings.target_column}={cls_val}"
        cls_mask = y_true == cls_val
        class_errors[cls_key] = _summarize_mask(
            cls_key, cls_mask, is_error, total_errors, bootstrap_resamples, confidence_level, rng
        )

    # 2. Sensitive / listed column slices
    cols_to_slice: list[str] = list(
        dict.fromkeys([c for c in [*settings.sensitive_columns, *slice_columns] if c in val_df.columns])
    )
    slice_errors: dict[str, SliceErrorSummary] = {}
    for col in cols_to_slice:
        col_vals = val_df[col].to_numpy()
        missing_mask = pd.isna(col_vals)
        if np.any(missing_mask):
            key_m = f"{col}=__MISSING__"
            slice_errors[key_m] = _summarize_mask(
                key_m, missing_mask, is_error, total_errors, bootstrap_resamples, confidence_level, rng
            )
        valid_vals = sorted(set(col_vals[~missing_mask].tolist()), key=str)[:20]
        for val in valid_vals:
            key = f"{col}={val}"
            mask = (~missing_mask) & (col_vals == val)
            slice_errors[key] = _summarize_mask(
                key, mask, is_error, total_errors, bootstrap_resamples, confidence_level, rng
            )

    # 3. Confidence bins
    bins = [
        ("low (<0.65)", max_conf < 0.65),
        ("medium [0.65, 0.80)", (max_conf >= 0.65) & (max_conf < 0.80)),
        ("high (>=0.80)", max_conf >= 0.80),
    ]
    confidence_bins = {
        label: _summarize_mask(
            label, mask, is_error, total_errors, bootstrap_resamples, confidence_level, rng
        )
        for label, mask in bins
    }

    ranked_slices = sorted(
        slice_errors.values(),
        key=lambda s: (-s.error_rate, -s.n_errors, s.slice_name),
    )
    top_error_slices = tuple(s.slice_name for s in ranked_slices if s.n_errors > 0)[:5]

    return ErrorDiagnosticsResult(
        n_val_rows=n_rows,
        n_errors=total_errors,
        overall_error_rate=round(overall_err_rate, 6),
        mean_error_confidence=round(mean_err_conf, 6),
        confident_error_fraction=round(confident_frac, 6),
        error_confidence_profile=profile,
        class_confusion=confusion,
        class_errors=class_errors,
        slice_errors=slice_errors,
        confidence_bins=confidence_bins,
        top_error_slices=top_error_slices,
    )
