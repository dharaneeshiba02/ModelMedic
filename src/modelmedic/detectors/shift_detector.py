"""Covariate / data-shift detector comparing TRAIN vs VALIDATION features only.

Why vault and test isolation rules exist:
    Data-shift detection uses TRAIN as the reference split and VALIDATION as the
    current split. It never inspects vault or test splits, never uses VAULT tokens,
    and performs all feature checks without any trained model or target labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import to_public_manifest
from modelmedic.detectors._shared import (
    load_sampled_train_or_val,
    resolve_feature_columns,
    scan_public_split_lazy,
)
from modelmedic.types import (
    ConfidenceInterval,
    DatasetSettings,
    FailureType,
    Finding,
    PublicSplitManifest,
    SplitManifest,
    SplitName,
)

_PSI_EPS = 1e-4
_MAX_DOMAIN_ROWS_PER_SPLIT = 3_000
_MAX_CAT_BUCKETS = 50


class FeatureShiftReport(BaseModel):
    """Per-feature shift metrics comparing TRAIN (reference) vs VALIDATION."""

    model_config = ConfigDict(frozen=True)

    feature: str
    kind: Literal["numeric", "categorical"]
    psi: float = Field(ge=0.0)
    raw_p_value: float = Field(ge=0.0, le=1.0)
    adj_p_value: float = Field(ge=0.0, le=1.0)
    train_missing_rate: float = Field(ge=0.0, le=1.0)
    val_missing_rate: float = Field(ge=0.0, le=1.0)
    missing_rate_gap: float = Field(ge=0.0, le=1.0)
    missing_adj_p_value: float = Field(ge=0.0, le=1.0)
    unseen_categories: tuple[str, ...] = ()
    unseen_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    shifted: bool = False


class ShiftInspectionResult(BaseModel):
    """Complete TRAIN vs VALIDATION covariate-shift inspection output."""

    model_config = ConfigDict(frozen=True)

    finding: Finding | None = None
    shifted_features: tuple[str, ...] = ()
    feature_reports: dict[str, FeatureShiftReport] = Field(default_factory=dict)
    domain_auc: float = Field(ge=0.0, le=1.0)
    domain_auc_ci: ConfidenceInterval
    domain_feature_importances: dict[str, float] = Field(default_factory=dict)
    label_prior_changed: bool = False
    label_prior_max_gap: float = Field(default=0.0, ge=0.0, le=1.0)
    label_prior_note: str = ""
    n_train_rows: int = Field(ge=1)
    n_val_rows: int = Field(ge=1)
    used_sampling: bool = False
    n_jobs_used: int = Field(ge=1)


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Adjust p-values using the Benjamini-Hochberg step-up FDR procedure."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, p_val = indexed[rank_rev]
        rank = rank_rev + 1
        candidate = min(1.0, (m / float(rank)) * p_val)
        running_min = min(running_min, candidate)
        adjusted[orig_idx] = running_min
    return adjusted


def _compute_psi(counts_ref: np.ndarray, counts_cur: np.ndarray) -> float:
    tot_ref = float(np.sum(counts_ref))
    tot_cur = float(np.sum(counts_cur))
    if tot_ref <= 0.0 or tot_cur <= 0.0:
        return 0.0
    p = np.maximum(counts_ref / tot_ref, _PSI_EPS)
    q = np.maximum(counts_cur / tot_cur, _PSI_EPS)
    p = p / float(np.sum(p))
    q = q / float(np.sum(q))
    return float(max(0.0, np.sum((q - p) * np.log(q / p))))


def _missingness_p_value(miss_tr: int, n_tr: int, miss_va: int, n_va: int) -> float:
    ok_tr = n_tr - miss_tr
    ok_va = n_va - miss_va
    if (miss_tr + miss_va) == 0 or (ok_tr + ok_va) == 0:
        return 1.0
    table = np.array([[miss_tr, ok_tr], [miss_va, ok_va]], dtype=np.float64)
    _, p_val, _, _ = chi2_contingency(table)
    return float(p_val)


def _analyze_numeric_feature(
    s_tr: pl.Series,
    s_va: pl.Series,
    n_bins: int,
) -> tuple[float, float, int, int]:
    n_miss_tr = s_tr.null_count()
    n_miss_va = s_va.null_count()
    x_tr = s_tr.drop_nulls().to_numpy().astype(np.float64, copy=False)
    x_va = s_va.drop_nulls().to_numpy().astype(np.float64, copy=False)
    x_tr = x_tr[np.isfinite(x_tr)]
    x_va = x_va[np.isfinite(x_va)]

    if len(x_tr) == 0 or len(x_va) == 0:
        counts_tr = np.array([len(x_tr), n_miss_tr], dtype=np.float64)
        counts_va = np.array([len(x_va), n_miss_va], dtype=np.float64)
        return _compute_psi(counts_tr, counts_va), 1.0, n_miss_tr, n_miss_va

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(x_tr, quantiles))
    if len(edges) < 2:
        const_val = edges[0]
        cnt_tr = np.array([np.sum(x_tr == const_val), np.sum(x_tr != const_val)], dtype=np.float64)
        cnt_va = np.array([np.sum(x_va == const_val), np.sum(x_va != const_val)], dtype=np.float64)
    else:
        edges = edges.astype(np.float64)
        edges[0] = -np.inf
        edges[-1] = np.inf
        cnt_tr = np.histogram(x_tr, bins=edges)[0].astype(np.float64)
        cnt_va = np.histogram(x_va, bins=edges)[0].astype(np.float64)

    if n_miss_tr + n_miss_va > 0:
        cnt_tr = np.append(cnt_tr, float(n_miss_tr))
        cnt_va = np.append(cnt_va, float(n_miss_va))

    psi = _compute_psi(cnt_tr, cnt_va)
    ks_res = ks_2samp(x_tr, x_va)
    p_val = float(getattr(ks_res, "pvalue", ks_res[1]))
    return psi, p_val, n_miss_tr, n_miss_va


def _analyze_categorical_feature(
    s_tr: pl.Series,
    s_va: pl.Series,
) -> tuple[float, float, int, int, tuple[str, ...], float]:
    n_miss_tr = s_tr.null_count()
    n_miss_va = s_va.null_count()
    tr_vals = [str(v) for v in s_tr.drop_nulls().to_list()]
    va_vals = [str(v) for v in s_va.drop_nulls().to_list()]
    n_va_total = s_va.len()

    if not tr_vals or not va_vals:
        cnt_tr = np.array([len(tr_vals), n_miss_tr], dtype=np.float64)
        cnt_va = np.array([len(va_vals), n_miss_va], dtype=np.float64)
        return _compute_psi(cnt_tr, cnt_va), 1.0, n_miss_tr, n_miss_va, (), 0.0

    tr_counts_map: dict[str, int] = {}
    for v in tr_vals:
        tr_counts_map[v] = tr_counts_map.get(v, 0) + 1

    sorted_cats = sorted(tr_counts_map.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(sorted_cats) > _MAX_CAT_BUCKETS:
        top_cats = [k for k, _ in sorted_cats[:_MAX_CAT_BUCKETS]]
        top_set = set(top_cats)
        all_tr_known = set(tr_counts_map.keys())
        buckets = [*top_cats, "__OTHER__"]
        tr_bucket_counts = {b: 0 for b in buckets}
        for k, cnt in sorted_cats:
            target_b = k if k in top_set else "__OTHER__"
            tr_bucket_counts[target_b] += cnt
    else:
        buckets = [k for k, _ in sorted_cats]
        all_tr_known = set(buckets)
        tr_bucket_counts = {k: cnt for k, cnt in sorted_cats}

    va_bucket_counts = {b: 0 for b in buckets}
    unseen_counts: dict[str, int] = {}
    for v in va_vals:
        if v in va_bucket_counts:
            va_bucket_counts[v] += 1
        elif v in all_tr_known and "__OTHER__" in va_bucket_counts:
            va_bucket_counts["__OTHER__"] += 1
        else:
            unseen_counts[v] = unseen_counts.get(v, 0) + 1

    unseen_total = sum(unseen_counts.values())
    unseen_names = tuple(sorted(unseen_counts.keys())[:20])
    unseen_rate = float(unseen_total / max(1, n_va_total))

    cnt_tr_list = [float(tr_bucket_counts[b]) for b in buckets]
    cnt_va_list = [float(va_bucket_counts[b]) for b in buckets]
    if unseen_total > 0:
        cnt_tr_list.append(0.0)
        cnt_va_list.append(float(unseen_total))

    cnt_tr_nonmiss = np.array(cnt_tr_list, dtype=np.float64)
    cnt_va_nonmiss = np.array(cnt_va_list, dtype=np.float64)
    active = (cnt_tr_nonmiss + cnt_va_nonmiss) > 0
    if int(np.sum(active)) >= 2:
        table = np.vstack([cnt_tr_nonmiss[active], cnt_va_nonmiss[active]])
        _, p_val, _, _ = chi2_contingency(table)
        p_val_f = float(p_val)
    else:
        p_val_f = 1.0

    if n_miss_tr + n_miss_va > 0:
        cnt_tr_all = np.append(cnt_tr_nonmiss, float(n_miss_tr))
        cnt_va_all = np.append(cnt_va_nonmiss, float(n_miss_va))
    else:
        cnt_tr_all = cnt_tr_nonmiss
        cnt_va_all = cnt_va_nonmiss

    psi = _compute_psi(cnt_tr_all, cnt_va_all)
    return psi, p_val_f, n_miss_tr, n_miss_va, unseen_names, unseen_rate


def _run_domain_classifier(
    train_pl: pl.DataFrame,
    val_pl: pl.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    n_resamples: int,
    n_jobs: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, ConfidenceInterval, dict[str, float]]:
    """Train a compact cross-validated domain classifier to separate TRAIN vs VALIDATION features."""
    rng = np.random.default_rng(seed)
    n_tr = min(train_pl.height, _MAX_DOMAIN_ROWS_PER_SPLIT)
    n_va = min(val_pl.height, _MAX_DOMAIN_ROWS_PER_SPLIT)
    if n_tr < 10 or n_va < 10 or not feature_cols:
        return 0.5, ConfidenceInterval(lower=0.5, upper=0.5, level=confidence_level), {}

    tr_sub = (
        train_pl.select(feature_cols).sample(n=n_tr, shuffle=True, seed=seed).to_pandas()
        if train_pl.height > n_tr
        else train_pl.select(feature_cols).to_pandas()
    )
    va_sub = (
        val_pl.select(feature_cols).sample(n=n_va, shuffle=True, seed=seed + 1).to_pandas()
        if val_pl.height > n_va
        else val_pl.select(feature_cols).to_pandas()
    )
    for col in categorical_cols:
        tr_sub[col] = tr_sub[col].astype("object").where(tr_sub[col].notna(), None).map(
            lambda v: None if v is None else str(v)
        )
        va_sub[col] = va_sub[col].astype("object").where(va_sub[col].notna(), None).map(
            lambda v: None if v is None else str(v)
        )

    import pandas as pd

    X_dom = pd.concat([tr_sub, va_sub], ignore_index=True)
    y_dom = np.concatenate([np.zeros(len(tr_sub), dtype=int), np.ones(len(va_sub), dtype=int)])

    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                (
                    "enc",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    ordered_cols = [*numeric_cols, *categorical_cols]
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = RandomForestClassifier(
        n_estimators=25,
        max_depth=5,
        n_jobs=n_jobs,
        random_state=seed,
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_proba = cross_val_predict(pipe, X_dom[ordered_cols], y_dom, cv=cv, method="predict_proba")
    scores = oof_proba[:, 1]
    auc = float(roc_auc_score(y_dom, scores))

    idx0 = np.flatnonzero(y_dom == 0)
    idx1 = np.flatnonzero(y_dom == 1)
    boot_aucs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        b0 = rng.choice(idx0, size=len(idx0), replace=True)
        b1 = rng.choice(idx1, size=len(idx1), replace=True)
        b_idx = np.concatenate([b0, b1])
        boot_aucs[b] = float(roc_auc_score(y_dom[b_idx], scores[b_idx]))

    alpha = 1.0 - confidence_level
    ci_low = min(auc, float(np.quantile(boot_aucs, alpha / 2.0)))
    ci_high = max(auc, float(np.quantile(boot_aucs, 1.0 - alpha / 2.0)))
    ci = ConfidenceInterval(lower=max(0.0, ci_low), upper=min(1.0, ci_high), level=confidence_level)

    pipe.fit(X_dom[ordered_cols], y_dom)
    raw_imps = pipe.named_steps["clf"].feature_importances_
    imp_map = {col: round(float(val), 6) for col, val in zip(ordered_cols, raw_imps, strict=True)}
    sorted_imps = dict(sorted(imp_map.items(), key=lambda kv: (-kv[1], kv[0])))
    return auc, ci, sorted_imps


def _check_label_prior_note(
    train_pl: pl.DataFrame,
    val_pl: pl.DataFrame,
    target_col: str,
    prior_gap_threshold: float,
    alpha: float,
) -> tuple[bool, float, str]:
    """Optional check comparing TRAIN vs VALIDATION class balance (never alters feature verdict)."""
    if target_col not in train_pl.columns or target_col not in val_pl.columns:
        return False, 0.0, "Label prior not checked (target column unavailable)."

    tr_s = [str(v) for v in train_pl[target_col].drop_nulls().to_list()]
    va_s = [str(v) for v in val_pl[target_col].drop_nulls().to_list()]
    if not tr_s or not va_s:
        return False, 0.0, "Label prior not checked (empty target column)."

    classes = sorted(set(tr_s) | set(va_s))
    tr_cnt = {c: 0 for c in classes}
    va_cnt = {c: 0 for c in classes}
    for v in tr_s:
        tr_cnt[v] += 1
    for v in va_s:
        va_cnt[v] += 1

    tr_n = len(tr_s)
    va_n = len(va_s)
    max_gap = 0.0
    max_cls = classes[0]
    for c in classes:
        gap = abs((va_cnt[c] / va_n) - (tr_cnt[c] / tr_n))
        if gap > max_gap:
            max_gap = gap
            max_cls = c

    p_val = 1.0
    if len(classes) >= 2:
        table = np.array([[tr_cnt[c] for c in classes], [va_cnt[c] for c in classes]], dtype=float)
        _, p_raw, _, _ = chi2_contingency(table)
        p_val = float(p_raw)

    changed = max_gap >= prior_gap_threshold and p_val < alpha
    if changed:
        tr_pct = tr_cnt[max_cls] / tr_n
        va_pct = va_cnt[max_cls] / va_n
        note = (
            f"Label prior shifted separately from features: max class balance change "
            f"{max_gap:.1%} on class '{max_cls}' ({tr_pct:.1%} -> {va_pct:.1%}, p={p_val:.4f})."
        )
    else:
        note = f"Label prior unchanged (max class balance diff {max_gap:.1%})."
    return changed, round(max_gap, 6), note


@dataclass(frozen=True)
class _RawFeatureStats:
    feature: str
    kind: Literal["numeric", "categorical"]
    psi: float
    raw_p: float
    tr_miss: float
    va_miss: float
    miss_gap: float
    unseen_cats: tuple[str, ...]
    unseen_rate: float


def inspect_data_shift(
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    *,
    app_settings: AppSettings | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    psi_threshold: float | None = None,
    auc_threshold: float | None = None,
    alpha: float | None = None,
    n_bins: int | None = None,
    missing_gap_threshold: float | None = None,
    prior_gap_threshold: float | None = None,
    bootstrap_resamples: int | None = None,
    sample_rows: int | None = None,
    memory_limit_mb: int | None = None,
    n_jobs: int | None = None,
    confidence_level: float = 0.95,
    seed: int | None = None,
) -> ShiftInspectionResult:
    """Detect covariate shift between TRAIN (reference) and VALIDATION features only."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")

    resolved_psi_thr = (
        psi_threshold
        if psi_threshold is not None
        else (app_settings.detector_shift_psi_threshold if app_settings else 0.20)
    )
    resolved_auc_thr = (
        auc_threshold
        if auc_threshold is not None
        else (app_settings.detector_shift_auc_threshold if app_settings else 0.65)
    )
    resolved_alpha = (
        alpha
        if alpha is not None
        else (app_settings.detector_shift_alpha if app_settings else 0.05)
    )
    resolved_n_bins = (
        n_bins
        if n_bins is not None
        else (app_settings.detector_shift_n_bins if app_settings else 10)
    )
    resolved_miss_thr = (
        missing_gap_threshold
        if missing_gap_threshold is not None
        else (app_settings.detector_shift_missing_gap_threshold if app_settings else 0.05)
    )
    resolved_prior_thr = (
        prior_gap_threshold
        if prior_gap_threshold is not None
        else (app_settings.detector_shift_prior_gap_threshold if app_settings else 0.05)
    )
    resolved_boot = (
        bootstrap_resamples
        if bootstrap_resamples is not None
        else (app_settings.verifier_bootstrap_resamples if app_settings else 200)
    )
    resolved_sample = (
        sample_rows
        if sample_rows is not None
        else (app_settings.detector_sample_rows if app_settings else 20_000)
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

    # Only ever consume TRAIN and VALIDATION overrides; never inspect vault or test entries.
    public_overrides = {
        k: v
        for k, v in (split_parquet_overrides or {}).items()
        if k in {SplitName.TRAIN, SplitName.VALIDATION}
    }

    train_pl, used_samp_tr = load_sampled_train_or_val(
        manifest=manifest,
        split_name=SplitName.TRAIN,
        overrides=public_overrides,
        stratify_col=None,
        max_rows=effective_max_rows,
        seed=resolved_seed,
    )
    val_pl, used_samp_va = load_sampled_train_or_val(
        manifest=manifest,
        split_name=SplitName.VALIDATION,
        overrides=public_overrides,
        stratify_col=None,
        max_rows=effective_max_rows,
        seed=resolved_seed + 1,
    )
    used_sampling = used_samp_tr or used_samp_va
    if train_pl.height == 0 or val_pl.height == 0:
        raise ValueError("TRAIN and VALIDATION must both be non-empty for shift detection.")

    excluded = {ROW_ID_COL, settings.target_column}
    if settings.id_column:
        excluded.add(settings.id_column)
    feature_cols = [c for c in train_pl.columns if c not in excluded and c in val_pl.columns]
    if not feature_cols:
        raise ValueError("No common feature columns found between TRAIN and VALIDATION.")

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    raw_records: list[_RawFeatureStats] = []
    raw_dist_p: list[float] = []
    raw_miss_p: list[float] = []

    n_tr = train_pl.height
    n_va = val_pl.height

    for col in feature_cols:
        s_tr = train_pl[col]
        s_va = val_pl[col]
        is_num = s_tr.dtype.is_numeric() and s_tr.dtype != pl.Boolean
        if is_num:
            numeric_cols.append(col)
            psi, p_dist, m_tr, m_va = _analyze_numeric_feature(s_tr, s_va, resolved_n_bins)
            unseen_cats: tuple[str, ...] = ()
            unseen_rate = 0.0
            kind: Literal["numeric", "categorical"] = "numeric"
        else:
            categorical_cols.append(col)
            psi, p_dist, m_tr, m_va, unseen_cats, unseen_rate = _analyze_categorical_feature(
                s_tr, s_va
            )
            kind = "categorical"

        p_miss = _missingness_p_value(m_tr, n_tr, m_va, n_va)
        tr_miss_rate = float(m_tr / n_tr)
        va_miss_rate = float(m_va / n_va)
        miss_gap = abs(va_miss_rate - tr_miss_rate)

        raw_dist_p.append(p_dist)
        raw_miss_p.append(p_miss)
        raw_records.append(
            _RawFeatureStats(
                feature=col,
                kind=kind,
                psi=psi,
                raw_p=p_dist,
                tr_miss=tr_miss_rate,
                va_miss=va_miss_rate,
                miss_gap=miss_gap,
                unseen_cats=unseen_cats,
                unseen_rate=unseen_rate,
            )
        )

    adj_dist_p = _benjamini_hochberg(raw_dist_p)
    adj_miss_p = _benjamini_hochberg(raw_miss_p)

    reports_unsorted: list[FeatureShiftReport] = []
    for idx, rec in enumerate(raw_records):
        adj_p = adj_dist_p[idx]
        adj_mp = adj_miss_p[idx]
        dist_shifted = rec.psi > resolved_psi_thr and adj_p < resolved_alpha
        miss_shifted = rec.miss_gap >= resolved_miss_thr and adj_mp < resolved_alpha
        shifted = dist_shifted or miss_shifted

        reports_unsorted.append(
            FeatureShiftReport(
                feature=rec.feature,
                kind=rec.kind,
                psi=round(rec.psi, 6),
                raw_p_value=round(rec.raw_p, 6),
                adj_p_value=round(adj_p, 6),
                train_missing_rate=round(rec.tr_miss, 6),
                val_missing_rate=round(rec.va_miss, 6),
                missing_rate_gap=round(rec.miss_gap, 6),
                missing_adj_p_value=round(adj_mp, 6),
                unseen_categories=rec.unseen_cats,
                unseen_rate=round(rec.unseen_rate, 6),
                shifted=shifted,
            )
        )

    reports_sorted = sorted(reports_unsorted, key=lambda r: (-r.psi, -r.missing_rate_gap, r.feature))
    feature_reports = {r.feature: r for r in reports_sorted}
    shifted_features = tuple(r.feature for r in reports_sorted if r.shifted)

    domain_auc, domain_ci, domain_imps = _run_domain_classifier(
        train_pl=train_pl,
        val_pl=val_pl,
        feature_cols=feature_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        n_resamples=resolved_boot,
        n_jobs=resolved_n_jobs,
        confidence_level=confidence_level,
        seed=resolved_seed,
    )

    prior_changed, prior_gap, prior_note = _check_label_prior_note(
        train_pl=train_pl,
        val_pl=val_pl,
        target_col=settings.target_column,
        prior_gap_threshold=resolved_prior_thr,
        alpha=resolved_alpha,
    )

    # Feature verdict depends solely on feature checks and feature-only domain classifier.
    domain_shifted = domain_auc > resolved_auc_thr and domain_ci.lower > resolved_auc_thr
    flagged = bool(shifted_features) or domain_shifted

    finding: Finding | None = None
    if flagged:
        max_psi = max((r.psi for r in reports_sorted), default=0.0)
        max_miss_gap = max((r.missing_rate_gap for r in reports_sorted), default=0.0)
        top_dom_cols = tuple(list(domain_imps.keys())[: min(3, len(domain_imps))])
        affected_cols = shifted_features if shifted_features else top_dom_cols

        evidence: dict[str, float] = {
            "domain_auc": round(domain_auc, 6),
            "domain_auc_ci_lower": round(domain_ci.lower, 6),
            "domain_auc_ci_upper": round(domain_ci.upper, 6),
            "max_psi": round(max_psi, 6),
            "max_missing_rate_gap": round(max_miss_gap, 6),
            "n_shifted_features": float(len(shifted_features)),
            "n_features_checked": float(len(feature_cols)),
            "n_train_rows": float(n_tr),
            "n_val_rows": float(n_va),
            "psi_threshold": float(resolved_psi_thr),
            "auc_threshold": float(resolved_auc_thr),
            "alpha": float(resolved_alpha),
            "label_prior_max_gap": prior_gap,
        }
        for r in reports_sorted:
            evidence[f"psi_{r.feature}"] = r.psi
            evidence[f"adj_p_{r.feature}"] = r.adj_p_value
            if r.missing_rate_gap > 0.0:
                evidence[f"missing_gap_{r.feature}"] = r.missing_rate_gap

        sev_raw = max(max_psi, max_miss_gap * 2.0, max(0.0, (domain_auc - 0.5) * 2.0))
        severity = round(min(1.0, max(0.0, sev_raw)), 6)

        shifted_desc = ", ".join(
            f"{name} (PSI={feature_reports[name].psi:.3f}, adj_p={feature_reports[name].adj_p_value:.4g}"
            + (
                f", miss_gap={feature_reports[name].missing_rate_gap:.1%}"
                if feature_reports[name].missing_rate_gap >= resolved_miss_thr
                else ""
            )
            + (
                f", unseen={feature_reports[name].unseen_categories[:3]}"
                if feature_reports[name].unseen_categories
                else ""
            )
            + ")"
            for name in affected_cols[:5]
        )
        top_imp_desc = ", ".join(f"{k}={v:.2f}" for k, v in list(domain_imps.items())[:3])
        note = (
            f"Feature shift detected between TRAIN ({n_tr} rows) and VALIDATION ({n_va} rows). "
            f"Top shifted features: {shifted_desc}. "
            f"Domain-classifier AUC={domain_auc:.3f} ({confidence_level:.0%} CI "
            f"[{domain_ci.lower:.3f}, {domain_ci.upper:.3f}]; top separating features: {top_imp_desc}). "
            f"{prior_note}"
        )

        finding = Finding(
            failure_type=FailureType.DATA_SHIFT,
            affected_group=affected_cols[0] if affected_cols else None,
            affected_columns=affected_cols,
            evidence_numbers=evidence,
            severity=severity,
            sample_size=n_va,
            confidence_interval=domain_ci,
            used_sampling=used_sampling,
            notes=note,
        )

    return ShiftInspectionResult(
        finding=finding,
        shifted_features=shifted_features,
        feature_reports=feature_reports,
        domain_auc=round(domain_auc, 6),
        domain_auc_ci=domain_ci,
        domain_feature_importances=domain_imps,
        label_prior_changed=prior_changed,
        label_prior_max_gap=prior_gap,
        label_prior_note=prior_note,
        n_train_rows=n_tr,
        n_val_rows=n_va,
        used_sampling=used_sampling,
        n_jobs_used=resolved_n_jobs,
    )


def detect_data_shift(
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    *,
    app_settings: AppSettings | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    psi_threshold: float | None = None,
    auc_threshold: float | None = None,
    alpha: float | None = None,
    n_bins: int | None = None,
    missing_gap_threshold: float | None = None,
    prior_gap_threshold: float | None = None,
    bootstrap_resamples: int | None = None,
    sample_rows: int | None = None,
    memory_limit_mb: int | None = None,
    n_jobs: int | None = None,
    confidence_level: float = 0.95,
    seed: int | None = None,
) -> Finding | None:
    """Detect covariate shift on VALIDATION vs TRAIN features and return top Finding."""
    return inspect_data_shift(
        manifest=manifest,
        settings=settings,
        app_settings=app_settings,
        split_parquet_overrides=split_parquet_overrides,
        psi_threshold=psi_threshold,
        auc_threshold=auc_threshold,
        alpha=alpha,
        n_bins=n_bins,
        missing_gap_threshold=missing_gap_threshold,
        prior_gap_threshold=prior_gap_threshold,
        bootstrap_resamples=bootstrap_resamples,
        sample_rows=sample_rows,
        memory_limit_mb=memory_limit_mb,
        n_jobs=n_jobs,
        confidence_level=confidence_level,
        seed=seed,
    ).finding


def measure_shift_accuracy_drop(
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    shifted_val_path: Path,
    *,
    min_drop: float = 0.03,
) -> tuple[bool, float, float, float]:
    """Check whether covariate shift materialized as >= `min_drop` VALIDATION accuracy drop.

    Uses TRAIN/VALIDATION schema & original clean VALIDATION vs `shifted_val_path` only;
    never touches vault or test splits. Returns `(materialized, clean_acc, shifted_acc, drop)`.
    """
    pub = to_public_manifest(manifest) if isinstance(manifest, SplitManifest) else manifest
    clean_val_pl = (
        scan_public_split_lazy(pub, SplitName.VALIDATION, {})
        .sort(ROW_ID_COL)
        .collect(engine="streaming")
    )
    shifted_val_pl = pl.scan_parquet(shifted_val_path).sort(ROW_ID_COL).collect(engine="streaming")
    if clean_val_pl.height == 0 or shifted_val_pl.height == 0:
        raise ValueError("Clean and shifted VALIDATION splits must both be non-empty.")

    clean_pd = clean_val_pl.to_pandas()
    shifted_pd = shifted_val_pl.to_pandas()
    feature_cols = resolve_feature_columns(list(clean_pd.columns), adapter, settings)

    classes = adapter.classes_
    clean_pred = classes[np.argmax(adapter.predict_proba(clean_pd[feature_cols]), axis=1)]
    shifted_pred = classes[np.argmax(adapter.predict_proba(shifted_pd[feature_cols]), axis=1)]

    clean_acc = float(np.mean(clean_pd[settings.target_column].to_numpy() == clean_pred))
    shifted_acc = float(np.mean(shifted_pd[settings.target_column].to_numpy() == shifted_pred))
    drop = clean_acc - shifted_acc
    return drop >= min_drop, round(clean_acc, 6), round(shifted_acc, 6), round(drop, 6)
