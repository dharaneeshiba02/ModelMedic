"""Confident-learning out-of-fold noisy-label detector (TRAIN and VALIDATION only).

Why VAULT and TEST isolation rules exist:
    Label-noise auditing runs strictly on TRAIN (and optionally validates schema on
    VALIDATION) via `PublicSplitManifest`. It never reads VAULT or TEST so downstream
    cleaning and verification remain unbiased.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.model_selection import StratifiedKFold

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.detectors._shared import (
    load_sampled_train_or_val,
    resolve_feature_columns,
    validate_public_overrides,
)
from modelmedic.types import (
    AdapterLevel,
    ConfidenceInterval,
    DatasetSettings,
    FailureType,
    Finding,
    PublicSplitManifest,
    SplitManifest,
    SplitName,
)

LOWER_CONFIDENCE_MARKER = "lower confidence: model saw these rows in training"


class NoiseInspectionResult(BaseModel):
    """Full confident-learning noisy-label inspection output on TRAIN."""

    model_config = ConfigDict(frozen=True)

    finding: Finding | None = None
    estimated_noise_rate: float = Field(ge=0.0, le=1.0)
    confidence_interval: ConfidenceInterval
    per_class_rates: dict[str, float] = Field(default_factory=dict)
    per_class_thresholds: dict[str, float] = Field(default_factory=dict)
    suspect_row_ids: tuple[int, ...] = ()
    n_suspects_total: int = Field(ge=0)
    n_train_rows: int = Field(ge=1)
    k_folds_used: int = Field(ge=0)
    lower_confidence: bool = False
    confidence_note: str = ""
    used_sampling: bool = False
    n_jobs_used: int = Field(ge=1)


def _map_labels_to_class_indices(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    lookup = {lbl: idx for idx, lbl in enumerate(classes.tolist())}
    indices = np.empty(len(y), dtype=np.int64)
    for i, val in enumerate(y.tolist()):
        if val not in lookup:
            raise ValueError(
                f"Target label {val!r} in TRAIN is missing from adapter.classes_ {classes.tolist()}."
            )
        indices[i] = lookup[val]
    return indices


def _compute_oof_probabilities(
    adapter: ModelAdapter,
    X_pd: pd.DataFrame,
    y_raw: np.ndarray,
    y_idx: np.ndarray,
    k_folds: int,
    chunk_size: int,
    seed: int,
) -> tuple[np.ndarray, int, bool, str]:
    """Compute OOF probabilities (REFITTABLE) or direct predict_proba (BLACK_BOX)."""
    n_rows = len(y_idx)
    n_classes = len(adapter.classes_)

    if adapter.capability_level == AdapterLevel.BLACK_BOX:
        proba = np.empty((n_rows, n_classes), dtype=np.float64)
        for start in range(0, n_rows, chunk_size):
            end = min(n_rows, start + chunk_size)
            proba[start:end] = adapter.predict_proba(X_pd.iloc[start:end])
        return proba, 0, True, LOWER_CONFIDENCE_MARKER

    _, class_counts = np.unique(y_idx, return_counts=True)
    min_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0
    effective_k = min(k_folds, min_count)
    if effective_k < 2:
        raise ValueError(
            f"Need at least 2 samples per class for stratified k-fold OOF detection, got {min_count}."
        )

    splitter = StratifiedKFold(n_splits=effective_k, shuffle=True, random_state=seed)
    oof_proba = np.empty((n_rows, n_classes), dtype=np.float64)
    for tr_idx, oof_idx in splitter.split(X_pd, y_idx):
        fold_adapter = adapter.clone_unfitted().fit(X_pd.iloc[tr_idx], y_raw[tr_idx])
        for start in range(0, len(oof_idx), chunk_size):
            batch_idx = oof_idx[start : start + chunk_size]
            oof_proba[batch_idx] = fold_adapter.predict_proba(X_pd.iloc[batch_idx])

    return oof_proba, effective_k, False, ""


def _bootstrap_noise_rate_ci(
    est_rate: float,
    n_rows: int,
    n_resamples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> ConfidenceInterval:
    boot = rng.binomial(n_rows, est_rate, size=n_resamples) / float(n_rows)
    alpha = 1.0 - confidence_level
    low = float(np.quantile(boot, alpha / 2.0))
    high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    low = min(low, est_rate)
    high = max(high, est_rate)
    return ConfidenceInterval(lower=max(0.0, low), upper=min(1.0, high), level=confidence_level)


def inspect_noisy_labels(
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    *,
    app_settings: AppSettings | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    k_folds: int | None = None,
    noise_rate_threshold: float | None = None,
    max_suspects: int | None = None,
    bootstrap_resamples: int | None = None,
    sample_rows: int | None = None,
    memory_limit_mb: int | None = None,
    n_jobs: int | None = None,
    confidence_level: float = 0.95,
    chunk_size: int = 10_000,
    seed: int | None = None,
) -> NoiseInspectionResult:
    """Estimate TRAIN label noise via confident-learning OOF probabilities."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    resolved_k = (
        k_folds if k_folds is not None else (app_settings.detector_noise_kfold if app_settings else 5)
    )
    resolved_rate_thr = (
        noise_rate_threshold
        if noise_rate_threshold is not None
        else (app_settings.detector_noise_rate_threshold if app_settings else 0.025)
    )
    resolved_max_suspects = (
        max_suspects
        if max_suspects is not None
        else (app_settings.detector_noise_max_suspects if app_settings else 1000)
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
    # Respect project cap (n_jobs <= 2) and scale row ceiling safely with configured RAM.
    resolved_n_jobs = min(max(1, raw_n_jobs), 2)
    effective_max_rows = min(resolved_sample, max(500, resolved_mem_mb * 100))
    resolved_seed = seed if seed is not None else (app_settings.random_seed if app_settings else 42)

    overrides = validate_public_overrides(split_parquet_overrides, "Noise detector")
    train_pl, used_sampling = load_sampled_train_or_val(
        manifest=manifest,
        split_name=SplitName.TRAIN,
        overrides=overrides,
        stratify_col=settings.target_column,
        max_rows=effective_max_rows,
        seed=resolved_seed,
    )
    if train_pl.height == 0:
        raise ValueError("TRAIN split is empty; cannot estimate label noise.")

    train_pd = train_pl.to_pandas()
    feature_cols = resolve_feature_columns(train_pl.columns, adapter, settings)
    X_pd = train_pd[feature_cols]
    y_raw = train_pd[settings.target_column].to_numpy()
    row_ids = train_pd[ROW_ID_COL].astype(int).to_numpy()

    classes = adapter.classes_
    n_classes = len(classes)
    y_idx = _map_labels_to_class_indices(y_raw, classes)

    oof_proba, k_used, lower_conf, conf_note = _compute_oof_probabilities(
        adapter=adapter,
        X_pd=X_pd,
        y_raw=y_raw,
        y_idx=y_idx,
        k_folds=resolved_k,
        chunk_size=chunk_size,
        seed=resolved_seed,
    )

    # Confident Learning per-class self-confidence thresholds t_j = E[p(y*=j) | given y=j].
    thresholds = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    for j in range(n_classes):
        cls_mask = y_idx == j
        if np.any(cls_mask):
            thresholds[j] = float(np.clip(np.mean(oof_proba[cls_mask, j]), 1.0 / n_classes, 0.999))

    n_rows = len(y_idx)
    pred_idx = np.argmax(oof_proba, axis=1)
    row_arange = np.arange(n_rows)
    p_pred = oof_proba[row_arange, pred_idx]
    p_given = oof_proba[row_arange, y_idx]

    is_suspect = (pred_idx != y_idx) & (p_pred >= thresholds[pred_idx])
    margin = p_pred - p_given

    suspect_positions = np.flatnonzero(is_suspect)
    # Rank by disagreement margin descending, then row_id ascending for determinism.
    order = np.lexsort((row_ids[suspect_positions], -margin[suspect_positions]))
    ranked_positions = suspect_positions[order]
    capped_ids = tuple(int(row_ids[pos]) for pos in ranked_positions[:resolved_max_suspects])

    n_suspects = len(suspect_positions)
    est_rate = float(n_suspects / n_rows)

    per_class_rates: dict[str, float] = {}
    per_class_thresholds: dict[str, float] = {}
    worst_class: str | None = None
    worst_class_rate = -1.0
    for j, cls_val in enumerate(classes.tolist()):
        cls_key = str(cls_val)
        cls_mask = y_idx == j
        cls_rate = float(np.mean(is_suspect[cls_mask])) if np.any(cls_mask) else 0.0
        per_class_rates[cls_key] = round(cls_rate, 6)
        per_class_thresholds[cls_key] = round(float(thresholds[j]), 6)
        if cls_rate > worst_class_rate:
            worst_class_rate = cls_rate
            worst_class = cls_key

    rng = np.random.default_rng(resolved_seed)
    ci = _bootstrap_noise_rate_ci(
        est_rate=est_rate,
        n_rows=n_rows,
        n_resamples=resolved_boot,
        confidence_level=confidence_level,
        rng=rng,
    )

    flagged = est_rate > resolved_rate_thr and ci.lower > resolved_rate_thr
    finding: Finding | None = None
    if flagged:
        evidence: dict[str, float] = {
            "estimated_noise_rate": round(est_rate, 6),
            "noise_rate_threshold": round(resolved_rate_thr, 6),
            "n_suspects_total": float(n_suspects),
            "n_suspects_returned": float(len(capped_ids)),
            "n_train_rows": float(n_rows),
            "k_folds": float(k_used),
            "lower_confidence": 1.0 if lower_conf else 0.0,
        }
        for cls_key, cls_rate in per_class_rates.items():
            evidence[f"class_noise_rate_{cls_key}"] = cls_rate

        per_class_text = ", ".join(f"{k}: {v:.1%}" for k, v in per_class_rates.items())
        base_note = (
            f"Estimated {est_rate:.1%} noisy labels in TRAIN "
            f"({n_suspects}/{n_rows} suspect rows; {confidence_level:.0%} CI "
            f"[{ci.lower:.1%}, {ci.upper:.1%}], threshold {resolved_rate_thr:.1%}). "
            f"Per-class rates: {per_class_text}."
        )
        note = f"{base_note} Note: {conf_note}." if conf_note else base_note

        finding = Finding(
            failure_type=FailureType.NOISY_LABELS,
            affected_group=f"{settings.target_column}={worst_class}" if worst_class is not None else None,
            affected_columns=(settings.target_column,),
            evidence_numbers=evidence,
            severity=round(min(1.0, max(0.0, est_rate)), 6),
            sample_size=n_rows,
            confidence_interval=ci,
            used_sampling=used_sampling,
            suspect_row_ids=capped_ids,
            per_class_rates=per_class_rates,
            notes=note,
        )

    return NoiseInspectionResult(
        finding=finding,
        estimated_noise_rate=round(est_rate, 6),
        confidence_interval=ci,
        per_class_rates=per_class_rates,
        per_class_thresholds=per_class_thresholds,
        suspect_row_ids=capped_ids,
        n_suspects_total=n_suspects,
        n_train_rows=n_rows,
        k_folds_used=k_used,
        lower_confidence=lower_conf,
        confidence_note=conf_note,
        used_sampling=used_sampling,
        n_jobs_used=resolved_n_jobs,
    )


def detect_noisy_labels(
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    *,
    app_settings: AppSettings | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    k_folds: int | None = None,
    noise_rate_threshold: float | None = None,
    max_suspects: int | None = None,
    bootstrap_resamples: int | None = None,
    sample_rows: int | None = None,
    memory_limit_mb: int | None = None,
    n_jobs: int | None = None,
    confidence_level: float = 0.95,
    chunk_size: int = 10_000,
    seed: int | None = None,
) -> Finding | None:
    """Detect label noise in TRAIN via confident-learning OOF probabilities."""
    return inspect_noisy_labels(
        adapter=adapter,
        manifest=manifest,
        settings=settings,
        app_settings=app_settings,
        split_parquet_overrides=split_parquet_overrides,
        k_folds=k_folds,
        noise_rate_threshold=noise_rate_threshold,
        max_suspects=max_suspects,
        bootstrap_resamples=bootstrap_resamples,
        sample_rows=sample_rows,
        memory_limit_mb=memory_limit_mb,
        n_jobs=n_jobs,
        confidence_level=confidence_level,
        chunk_size=chunk_size,
        seed=seed,
    ).finding
