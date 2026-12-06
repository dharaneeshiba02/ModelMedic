"""Root-cause diagnostics combining error slicing, Fairlearn metrics, SHAP, and permutation importance.

Why vault and test isolation rules apply here:
    Diagnostics analyze only VALIDATION (and never touch vault or test splits).
    `run_diagnostics` produces factual evidence (`Diagnosis`) without picking or
    recommending any repair — that decision belongs strictly to the Smart Chooser.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.settings_loader import AppSettings
from modelmedic.detectors._shared import (
    load_sampled_train_or_val,
    resolve_feature_columns,
    validate_public_overrides,
)
from modelmedic.diagnostics.error_diag import (
    ErrorDiagnosticsResult,
    SliceErrorSummary,
    run_error_diagnostics,
)
from modelmedic.diagnostics.fairlearn_diag import (
    FairlearnDiagnosticsResult,
    run_fairlearn_diagnostics,
)
from modelmedic.diagnostics.shap_diag import ShapDiagnosticsResult, run_shap_diagnostics
from modelmedic.types import (
    DatasetSettings,
    Diagnosis,
    FailureType,
    Finding,
    PublicSplitManifest,
    SplitManifest,
    SplitName,
)


class _ProbaClassifierProxy(BaseEstimator):
    """Lightweight sklearn-compatible proxy delegating predictions solely to `predict_proba`."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self.adapter = adapter
        self.classes_ = adapter.classes_

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> _ProbaClassifierProxy:
        del X, y
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.adapter.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.adapter.predict_proba(X)


def compute_permutation_importance(
    adapter: ModelAdapter,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    n_repeats: int = 5,
    max_rows: int = 2_000,
    n_jobs: int = 1,
    seed: int = 42,
) -> dict[str, float]:
    """Compute core sklearn permutation importance on VALIDATION using predict_proba."""
    if len(X_val) == 0:
        return {}
    cap_rows = min(len(X_val), max_rows)
    if len(X_val) > cap_rows:
        X_sub = X_val.sample(n=cap_rows, random_state=seed)
        pos = X_val.index.get_indexer(X_sub.index)
        y_sub = y_val[pos]
    else:
        X_sub = X_val
        y_sub = y_val

    proxy = _ProbaClassifierProxy(adapter)
    result = permutation_importance(
        estimator=proxy,
        X=X_sub,
        y=y_sub,
        scoring="accuracy",
        n_repeats=n_repeats,
        n_jobs=min(max(1, n_jobs), 2),
        random_state=seed,
    )
    means = np.maximum(0.0, np.asarray(result.importances_mean, dtype=np.float64))
    total = float(np.sum(means))
    cols = list(X_sub.columns)
    if total > 0.0:
        scores = {col: round(float(val / total), 6) for col, val in zip(cols, means, strict=True)}
    else:
        scores = {col: 0.0 for col in cols}
    return dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])))


def _summarize_finding_evidence(
    finding: Finding,
    error_res: ErrorDiagnosticsResult,
    fairlearn_res: FairlearnDiagnosticsResult,
    perm_importance: dict[str, float],
) -> dict[str, Any]:
    """Build purely factual diagnostic evidence for one ranked Finding (no repair advice)."""
    top_features = list(perm_importance.keys())[:3]
    summary: dict[str, Any] = {
        "failure_type": finding.failure_type.value,
        "severity": finding.severity,
        "affected_group": finding.affected_group,
        "affected_columns": list(finding.affected_columns),
        "top_important_features": top_features,
    }
    if finding.failure_type == FailureType.SUBGROUP_DROP and finding.affected_group:
        grp_slice = error_res.slice_errors.get(finding.affected_group)
        grp_metrics = fairlearn_res.per_group_metrics.get(finding.affected_group, {})
        summary["group_error_rate"] = grp_slice.error_rate if grp_slice is not None else None
        summary["group_error_share"] = (
            grp_slice.share_of_total_errors if grp_slice is not None else None
        )
        summary["group_fairlearn_metrics"] = grp_metrics
    elif finding.failure_type == FailureType.NOISY_LABELS:
        summary["error_confidence_profile"] = error_res.error_confidence_profile
        summary["confident_error_fraction"] = error_res.confident_error_fraction
        summary["mean_error_confidence"] = error_res.mean_error_confidence
        summary["suspect_count"] = len(finding.suspect_row_ids)
        summary["per_class_rates"] = finding.per_class_rates
    elif finding.failure_type == FailureType.DATA_SHIFT:
        summary["shifted_features_in_finding"] = list(finding.affected_columns)
        summary["overall_val_error_rate"] = error_res.overall_error_rate
    return summary


def run_diagnostics(
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    findings: Sequence[Finding] = (),
    app_settings: AppSettings | None = None,
    *,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    sample_rows: int | None = None,
    shap_max_rows: int | None = None,
    perm_repeats: int | None = None,
    perm_max_rows: int | None = None,
    max_groups: int | None = None,
    bootstrap_resamples: int | None = None,
    memory_limit_mb: int | None = None,
    n_jobs: int | None = None,
    chunk_size: int = 10_000,
    seed: int | None = None,
) -> Diagnosis:
    """Run core + optional diagnostics on VALIDATION and combine into a factual Diagnosis."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    resolved_sample = (
        sample_rows
        if sample_rows is not None
        else (app_settings.detector_sample_rows if app_settings else 20_000)
    )
    resolved_shap_max = (
        shap_max_rows
        if shap_max_rows is not None
        else (app_settings.detector_shap_max_rows if app_settings else 1_000)
    )
    resolved_perm_repeats = (
        perm_repeats
        if perm_repeats is not None
        else (app_settings.detector_perm_repeats if app_settings else 5)
    )
    resolved_perm_max = (
        perm_max_rows
        if perm_max_rows is not None
        else (app_settings.detector_perm_max_rows if app_settings else 2_000)
    )
    resolved_max_groups = (
        max_groups
        if max_groups is not None
        else (app_settings.detector_max_groups if app_settings else 20)
    )
    resolved_boot = (
        bootstrap_resamples
        if bootstrap_resamples is not None
        else (app_settings.verifier_bootstrap_resamples if app_settings else 200)
    )
    resolved_mem_mb = (
        memory_limit_mb
        if memory_limit_mb is not None
        else (app_settings.memory_limit_mb if app_settings else 1500)
    )
    raw_n_jobs = n_jobs if n_jobs is not None else (app_settings.n_jobs if app_settings else 1)
    resolved_n_jobs = min(max(1, raw_n_jobs), 2)
    effective_max_rows = min(resolved_sample, max(500, resolved_mem_mb * 100))
    resolved_seed = seed if seed is not None else (app_settings.random_seed if app_settings else 42)
    confident_thr = app_settings.detector_noise_conf_threshold if app_settings else 0.75

    overrides = validate_public_overrides(split_parquet_overrides, "Diagnostics")
    strat_col = settings.sensitive_columns[0] if settings.sensitive_columns else settings.target_column
    val_pl, used_sampling = load_sampled_train_or_val(
        manifest=manifest,
        split_name=SplitName.VALIDATION,
        overrides=overrides,
        stratify_col=strat_col,
        max_rows=effective_max_rows,
        seed=resolved_seed,
    )
    if val_pl.height == 0:
        raise ValueError("VALIDATION split is empty; cannot run diagnostics.")

    val_pd = val_pl.to_pandas()
    feature_cols = resolve_feature_columns(val_pl.columns, adapter, settings)
    X_val = val_pd[feature_cols]
    y_val = val_pd[settings.target_column].to_numpy()

    proba_parts: list[np.ndarray] = []
    for start in range(0, len(X_val), chunk_size):
        proba_parts.append(adapter.predict_proba(X_val.iloc[start : start + chunk_size]))
    proba = np.vstack(proba_parts)
    classes = adapter.classes_
    y_pred = classes[np.argmax(proba, axis=1)]

    # Extra slice columns from findings (bounded so wide datasets stay readable)
    finding_slice_cols = [
        col
        for f in findings
        for col in f.affected_columns
        if col in val_pd.columns and col != settings.target_column
    ]
    error_res = run_error_diagnostics(
        val_df=val_pd,
        y_true=y_val,
        y_pred=y_pred,
        proba=proba,
        settings=settings,
        slice_columns=finding_slice_cols[:5],
        confident_threshold=confident_thr,
        bootstrap_resamples=resolved_boot,
        seed=resolved_seed,
    )
    fairlearn_res = run_fairlearn_diagnostics(
        val_df=val_pd,
        y_true=y_val,
        y_pred=y_pred,
        settings=settings,
        classes=classes.tolist(),
        max_groups=resolved_max_groups,
    )
    shap_res = run_shap_diagnostics(
        adapter=adapter,
        X_val=X_val,
        max_rows=resolved_shap_max,
        seed=resolved_seed,
    )
    perm_imp = compute_permutation_importance(
        adapter=adapter,
        X_val=X_val,
        y_val=y_val,
        n_repeats=resolved_perm_repeats,
        max_rows=resolved_perm_max,
        n_jobs=resolved_n_jobs,
        seed=resolved_seed,
    )

    ranked_findings = tuple(sorted(findings, key=lambda f: f.severity, reverse=True))
    per_group_metrics: dict[str, dict[str, float]] = {
        k: dict(v) for k, v in fairlearn_res.per_group_metrics.items()
    }
    for slice_name, slice_sum in error_res.slice_errors.items():
        entry = per_group_metrics.setdefault(slice_name, {})
        entry["error_rate"] = slice_sum.error_rate
        entry["error_ci_lower"] = slice_sum.confidence_interval.lower
        entry["error_ci_upper"] = slice_sum.confidence_interval.upper
        entry["slice_size"] = float(slice_sum.slice_size)
        entry["error_share"] = slice_sum.share_of_total_errors

    diagnostics_skipped: dict[str, str] = {}
    if fairlearn_res.skipped_optional_reason:
        diagnostics_skipped["fairlearn"] = fairlearn_res.skipped_optional_reason
    if shap_res.status == "skipped" and shap_res.skipped_reason:
        diagnostics_skipped["shap"] = shap_res.skipped_reason

    error_patterns_dict = error_res.model_dump()
    ranked_evidence = [
        _summarize_finding_evidence(f, error_res, fairlearn_res, perm_imp)
        for f in ranked_findings
    ]

    group_representation: dict[str, dict[str, Any]] = {}
    subgroup_cols: set[str] = set()
    shift_cols: set[str] = set()
    for f in ranked_findings:
        if f.failure_type == FailureType.SUBGROUP_DROP:
            subgroup_cols.update(f.affected_columns)
            if f.affected_group:
                ev = f.evidence_numbers
                rep_entry = {
                    "train_share": float(ev.get("train_share", 0.0)),
                    "val_share": float(ev.get("val_share", 0.0)),
                    "representation_ratio": float(ev.get("representation_ratio", 1.0)),
                    "underrepresented_in_training": ev.get("underrepresented_in_training", 0.0) > 0.5,
                }
                group_representation[f.affected_group] = rep_entry
                pg_entry = per_group_metrics.setdefault(f.affected_group, {})
                pg_entry["train_share"] = rep_entry["train_share"]
                pg_entry["val_share"] = rep_entry["val_share"]
                pg_entry["representation_ratio"] = rep_entry["representation_ratio"]
                pg_entry["underrepresented_in_training"] = 1.0 if rep_entry["underrepresented_in_training"] else 0.0
        elif f.failure_type == FailureType.DATA_SHIFT:
            shift_cols.update(f.affected_columns)

    shift_explained_by_group = bool(subgroup_cols and shift_cols and shift_cols.issubset(subgroup_cols))
    shift_explanation = (
        "shift explained by group composition"
        if shift_explained_by_group
        else ("independent shift" if shift_cols else "none")
    )

    structured_evidence: dict[str, Any] = {
        "n_val_rows": len(X_val),
        "used_sampling": used_sampling,
        "n_jobs_used": resolved_n_jobs,
        "overall_metrics": fairlearn_res.overall_metrics,
        "disparity_summary": fairlearn_res.disparity_summary,
        "fairlearn_backend": fairlearn_res.backend_used,
        "permutation_importance": perm_imp,
        "top_features": list(perm_imp.keys())[:5],
        "shap": shap_res.model_dump(),
        "diagnostics_skipped": diagnostics_skipped,
        "ranked_finding_evidence": ranked_evidence,
        "group_representation": group_representation,
        "has_underrepresented_group": any(
            v["underrepresented_in_training"] for v in group_representation.values()
        ),
        "min_representation_ratio": min(
            (v["representation_ratio"] for v in group_representation.values()),
            default=1.0,
        ),
        "shift_explained_by_group_composition": shift_explained_by_group,
        "shift_explanation": shift_explanation,
    }

    return Diagnosis(
        findings=ranked_findings,
        feature_importance=perm_imp,
        per_group_metrics=per_group_metrics,
        error_patterns=error_patterns_dict,
        structured_evidence=structured_evidence,
    )


__all__ = [
    "ErrorDiagnosticsResult",
    "FairlearnDiagnosticsResult",
    "ShapDiagnosticsResult",
    "SliceErrorSummary",
    "compute_permutation_importance",
    "run_diagnostics",
    "run_error_diagnostics",
    "run_fairlearn_diagnostics",
    "run_shap_diagnostics",
]
