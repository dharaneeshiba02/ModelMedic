"""Per-group fairness / slice metric diagnostics (core fallback + optional fairlearn)."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import accuracy_score, recall_score

from modelmedic.types import DatasetSettings


class FairlearnDiagnosticsResult(BaseModel):
    """Per-group accuracy, recall, selection rate, and summary gaps on VALIDATION."""

    model_config = ConfigDict(frozen=True)

    backend_used: Literal["fairlearn", "core_fallback"]
    skipped_optional_reason: str | None = None
    per_group_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    overall_metrics: dict[str, float] = Field(default_factory=dict)
    disparity_summary: dict[str, float] = Field(default_factory=dict)


def _metric_callables(positive_label: Any) -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    def _acc(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(accuracy_score(yt, yp))

    def _rec(yt: np.ndarray, yp: np.ndarray) -> float:
        labels = sorted(set(yt.tolist()) | set(yp.tolist()), key=str)
        if not labels:
            return 0.0
        return float(recall_score(yt, yp, labels=labels, average="macro", zero_division=0))

    def _sel(yt: np.ndarray, yp: np.ndarray) -> float:
        del yt
        if len(yp) == 0:
            return 0.0
        return float(np.mean(yp == positive_label))

    return {"accuracy": _acc, "recall": _rec, "selection_rate": _sel}


def _compute_core_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_series: pd.Series,
    col_name: str,
    metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]],
    max_groups: int,
) -> dict[str, dict[str, float]]:
    col_vals = sensitive_series.to_numpy()
    valid_mask = ~pd.isna(col_vals)
    unique_vals = sorted(set(col_vals[valid_mask].tolist()), key=str)
    groups = [(val, valid_mask & (col_vals == val)) for val in unique_vals]
    groups.sort(key=lambda item: (-int(np.sum(item[1])), str(item[0])))

    rows: dict[str, dict[str, float]] = {}
    for val, mask in groups[:max_groups]:
        n_g = int(np.sum(mask))
        if n_g == 0:
            continue
        yt_g = y_true[mask]
        yp_g = y_pred[mask]
        rows[f"{col_name}={val}"] = {
            "accuracy": round(metric_fns["accuracy"](yt_g, yp_g), 6),
            "recall": round(metric_fns["recall"](yt_g, yp_g), 6),
            "selection_rate": round(metric_fns["selection_rate"](yt_g, yp_g), 6),
            "n_rows": float(n_g),
        }
    return rows


def run_fairlearn_diagnostics(
    val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    settings: DatasetSettings,
    classes: Sequence[object],
    *,
    max_groups: int = 20,
    prefer_fairlearn: bool = True,
) -> FairlearnDiagnosticsResult:
    """Compute per-group metric tables via optional fairlearn or exact core fallback."""
    pos_label = settings.positive_label
    if classes and pos_label not in list(classes):
        pos_label = classes[-1]

    metric_fns = _metric_callables(pos_label)
    overall = {
        name: round(fn(y_true, y_pred), 6)
        for name, fn in metric_fns.items()
    }

    sens_cols = [c for c in settings.sensitive_columns if c in val_df.columns]
    if not sens_cols:
        return FairlearnDiagnosticsResult(
            backend_used="core_fallback",
            skipped_optional_reason=None,
            per_group_metrics={},
            overall_metrics=overall,
            disparity_summary={},
        )

    metric_frame_cls: Any = None
    skipped_reason: str | None = None
    if prefer_fairlearn:
        try:
            fl_metrics = importlib.import_module("fairlearn.metrics")
            metric_frame_cls = getattr(fl_metrics, "MetricFrame", None)
        except ImportError:
            metric_frame_cls = None
            skipped_reason = "fairlearn not installed; used core per-group fallback (D-M2-01)"
    else:
        skipped_reason = "fairlearn disabled by caller; used core per-group fallback"

    backend: Literal["fairlearn", "core_fallback"] = (
        "fairlearn" if metric_frame_cls is not None else "core_fallback"
    )
    per_group: dict[str, dict[str, float]] = {}

    for col in sens_cols:
        if metric_frame_cls is not None:
            sens_series = val_df[col].where(val_df[col].notna(), "__MISSING__")
            mf = metric_frame_cls(
                metrics=metric_fns,
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=sens_series,
            )
            by_group_df: pd.DataFrame = mf.by_group
            counts = sens_series.value_counts()
            ordered_keys = sorted(
                by_group_df.index.tolist(),
                key=lambda k: (-int(counts.get(k, 0)), str(k)),
            )[:max_groups]
            for grp_val in ordered_keys:
                if grp_val == "__MISSING__":
                    continue
                row = by_group_df.loc[grp_val]
                per_group[f"{col}={grp_val}"] = {
                    "accuracy": round(float(row["accuracy"]), 6),
                    "recall": round(float(row["recall"]), 6),
                    "selection_rate": round(float(row["selection_rate"]), 6),
                    "n_rows": float(counts.get(grp_val, 0)),
                }
        else:
            per_group.update(
                _compute_core_metrics(
                    y_true=y_true,
                    y_pred=y_pred,
                    sensitive_series=val_df[col],
                    col_name=col,
                    metric_fns=metric_fns,
                    max_groups=max_groups,
                )
            )

    disparity: dict[str, float] = {}
    if per_group:
        accs = [m["accuracy"] for m in per_group.values()]
        recs = [m["recall"] for m in per_group.values()]
        sels = [m["selection_rate"] for m in per_group.values()]
        disparity = {
            "accuracy_min": min(accs),
            "accuracy_max_gap": round(overall["accuracy"] - min(accs), 6),
            "recall_max_gap": round(overall["recall"] - min(recs), 6),
            "selection_rate_diff": round(max(sels) - min(sels), 6),
        }

    return FairlearnDiagnosticsResult(
        backend_used=backend,
        skipped_optional_reason=skipped_reason,
        per_group_metrics=per_group,
        overall_metrics=overall,
        disparity_summary=disparity,
    )
