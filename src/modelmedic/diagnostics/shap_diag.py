"""Optional sampled SHAP feature importance diagnostics (D-M2-01).

Skips cleanly with an explicit reason for BLACK_BOX adapters, non-tree/linear
models, or whenever optional `shap` is not installed.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.base import is_classifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from modelmedic.adapters.base import ModelAdapter
from modelmedic.types import AdapterLevel

_TREE_CLS_TYPES = (
    DecisionTreeClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
_LINEAR_CLS_TYPES = (LogisticRegression, RidgeClassifier, SGDClassifier)


class ShapDiagnosticsResult(BaseModel):
    """SHAP importance summary or explicit skipped reason."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "skipped"]
    skipped_reason: str | None = None
    feature_importance: dict[str, float] = Field(default_factory=dict)
    rows_used: int = Field(ge=0)


def _extract_model_for_shap(adapter: ModelAdapter) -> tuple[Any, Any]:
    raw_model = getattr(adapter, "_model", None)
    if raw_model is None:
        return None, None
    if isinstance(raw_model, Pipeline) and len(raw_model.steps) >= 1:
        pre = Pipeline(raw_model.steps[:-1]) if len(raw_model.steps) > 1 else None
        est = raw_model.steps[-1][1]
        return pre, est
    return None, raw_model


def _mean_abs_shap_by_column(
    values: Any,
    transformed_names: Sequence[str],
    orig_features: Sequence[str],
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 3:
        # Multiclass SHAP shape may be (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
        if arr.shape[0] == len(transformed_names):
            mean_abs = np.mean(np.abs(arr), axis=(1, 2))
        elif arr.shape[1] == len(transformed_names):
            mean_abs = np.mean(np.abs(arr), axis=(0, 2))
        else:
            mean_abs = np.mean(np.abs(arr), axis=(0, 1))
    elif arr.ndim == 2:
        mean_abs = np.mean(np.abs(arr), axis=0)
    else:
        return {}

    agg: dict[str, float] = {col: 0.0 for col in orig_features}
    for feat_name, score in zip(transformed_names, mean_abs.tolist(), strict=False):
        matched = next((col for col in orig_features if col in feat_name), None)
        if matched is not None:
            agg[matched] += float(score)

    total = sum(agg.values())
    if total > 0.0:
        agg = {k: round(v / total, 6) for k, v in agg.items()}
    return dict(sorted(agg.items(), key=lambda kv: (-kv[1], kv[0])))


def run_shap_diagnostics(
    adapter: ModelAdapter,
    X_val: pd.DataFrame,
    *,
    max_rows: int = 1_000,
    seed: int = 42,
) -> ShapDiagnosticsResult:
    """Compute sampled SHAP importances for refittable tree/linear models, else skip cleanly."""
    if adapter.capability_level == AdapterLevel.BLACK_BOX:
        return ShapDiagnosticsResult(
            status="skipped",
            skipped_reason=(
                "skipped: BLACK_BOX adapter cannot expose internals for tree/linear SHAP (D-M2-01)"
            ),
            rows_used=0,
        )

    pre, est = _extract_model_for_shap(adapter)
    if est is None or not is_classifier(est):
        return ShapDiagnosticsResult(
            status="skipped",
            skipped_reason="skipped: adapter does not wrap a refittable tree/linear classifier",
            rows_used=0,
        )

    is_tree = isinstance(est, _TREE_CLS_TYPES) or "XGB" in type(est).__name__ or "LGBM" in type(est).__name__ or "CatBoost" in type(est).__name__
    is_linear = isinstance(est, _LINEAR_CLS_TYPES)
    if not (is_tree or is_linear):
        return ShapDiagnosticsResult(
            status="skipped",
            skipped_reason=(
                f"skipped: estimator '{type(est).__name__}' is not a supported tree or linear model"
            ),
            rows_used=0,
        )

    try:
        shap_mod = importlib.import_module("shap")
    except ImportError:
        return ShapDiagnosticsResult(
            status="skipped",
            skipped_reason="skipped: optional dependency 'shap' is not installed (D-M2-01)",
            rows_used=0,
        )

    n_sample = min(len(X_val), max_rows)
    if n_sample == 0:
        return ShapDiagnosticsResult(
            status="skipped",
            skipped_reason="skipped: validation sample is empty",
            rows_used=0,
        )
    X_sub = X_val.sample(n=n_sample, random_state=seed) if len(X_val) > n_sample else X_val
    orig_features = list(X_sub.columns)

    if pre is not None:
        X_mat = pre.transform(X_sub)
        try:
            trans_names = [str(c) for c in pre.get_feature_names_out(orig_features)]
        except Exception:
            trans_names = [f"f_{i}" for i in range(X_mat.shape[1])]
    else:
        X_mat = X_sub.to_numpy()
        trans_names = list(orig_features)

    try:
        explainer = (
            shap_mod.TreeExplainer(est) if is_tree else shap_mod.LinearExplainer(est, X_mat)
        )
        shap_vals = explainer.shap_values(X_mat)
        if isinstance(shap_vals, list):
            shap_vals = np.stack([np.asarray(v) for v in shap_vals], axis=0)
        imp = _mean_abs_shap_by_column(shap_vals, trans_names, orig_features)
    except Exception as exc:
        return ShapDiagnosticsResult(
            status="skipped",
            skipped_reason=f"skipped: shap execution failed ({type(exc).__name__}: {exc})",
            rows_used=0,
        )

    return ShapDiagnosticsResult(
        status="ok",
        skipped_reason=None,
        feature_importance=imp,
        rows_used=n_sample,
    )
