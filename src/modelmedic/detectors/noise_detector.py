"""Confident-learning out-of-fold noisy-label detector (TRAIN and VALIDATION only).

Why VAULT and TEST isolation rules exist:
    Label-noise auditing runs strictly on TRAIN (and optionally validates schema on
    VALIDATION) via `PublicSplitManifest`. It never reads VAULT or TEST so downstream
    cleaning and verification remain unbiased.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import binomtest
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
    suspect_top_group: str | None = None
    suspect_group_concentration: float | None = Field(default=None, ge=0.0, le=1.0)
    suspect_group_chance_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    suspect_group_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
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


def _seed_fold_clone(fold_adapter: ModelAdapter, seed: int) -> None:
    """Seed unfitted fold estimator clones deterministically without mutating original adapter."""
    raw = getattr(fold_adapter, "_model", None)
    if raw is None or not hasattr(raw, "set_params"):
        return
    if type(raw).__name__ == "CatBoostClassifier":
        raw.set_params(random_seed=seed)
        return
    if hasattr(raw, "get_params"):
        try:
            params = raw.get_params(deep=True)
        except Exception:
            return
        updates = {
            k: seed
            for k in params
            if k == "random_state" or k.endswith("__random_state") or k == "random_seed" or k.endswith("__random_seed")
        }
        if updates:
            raw.set_params(**updates)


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
    for fold_idx, (tr_idx, oof_idx) in enumerate(splitter.split(X_pd, y_idx)):
        clone_adapter = adapter.clone_unfitted()
        _seed_fold_clone(clone_adapter, seed + fold_idx)
        fold_adapter = clone_adapter.fit(X_pd.iloc[tr_idx], y_raw[tr_idx])
        for start in range(0, len(oof_idx), chunk_size):
            batch_idx = oof_idx[start : start + chunk_size]
            oof_proba[batch_idx] = fold_adapter.predict_proba(X_pd.iloc[batch_idx])

    return oof_proba, effective_k, False, ""


@dataclass(frozen=True)
class OOFNoiseRanking:
    """Uncapped out-of-fold confident-learning ranking over TRAIN rows."""

    oof_proba: np.ndarray
    y_idx: np.ndarray
    pred_idx: np.ndarray
    pred_labels: np.ndarray
    p_pred: np.ndarray
    p_given: np.ndarray
    margin: np.ndarray
    thresholds: np.ndarray
    is_suspect: np.ndarray
    ranked_positions: np.ndarray
    k_folds_used: int
    lower_confidence: bool
    confidence_note: str


def compute_oof_noise_ranking(
    adapter: ModelAdapter,
    X_pd: pd.DataFrame,
    y_raw: np.ndarray,
    row_ids: np.ndarray,
    *,
    k_folds: int = 5,
    chunk_size: int = 10_000,
    seed: int = 42,
    allow_black_box: bool = False,
) -> OOFNoiseRanking:
    """Compute OOF probabilities and uncapped confident-learning suspect ranking on TRAIN."""
    if not allow_black_box and adapter.capability_level != AdapterLevel.REFITTABLE:
        raise ValueError(
            f"OOF k-fold suspect ranking requires a REFITTABLE adapter, got {adapter.capability_level.value}."
        )

    classes = adapter.classes_
    n_classes = len(classes)
    y_idx = _map_labels_to_class_indices(y_raw, classes)

    oof_proba, k_used, lower_conf, conf_note = _compute_oof_probabilities(
        adapter=adapter,
        X_pd=X_pd,
        y_raw=y_raw,
        y_idx=y_idx,
        k_folds=k_folds,
        chunk_size=chunk_size,
        seed=seed,
    )

    # Confident Learning per-class self-confidence thresholds t_j = E[p(y*=j) | given y=j].
    thresholds = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    for j in range(n_classes):
        cls_mask = y_idx == j
        if np.any(cls_mask):
            thresholds[j] = float(np.clip(np.mean(oof_proba[cls_mask, j]), 1.0 / n_classes, 0.999))

    n_rows = len(y_idx)
    pred_idx = np.argmax(oof_proba, axis=1)
    pred_labels = classes[pred_idx]
    row_arange = np.arange(n_rows)
    p_pred = oof_proba[row_arange, pred_idx]
    p_given = oof_proba[row_arange, y_idx]

    is_suspect = (pred_idx != y_idx) & (p_pred >= thresholds[pred_idx])
    margin = p_pred - p_given

    suspect_positions = np.flatnonzero(is_suspect)
    # Rank by disagreement margin descending, then row_id ascending for determinism.
    if len(suspect_positions) > 0:
        order = np.lexsort((row_ids[suspect_positions], -margin[suspect_positions]))
        ranked_positions = suspect_positions[order]
    else:
        ranked_positions = np.empty(0, dtype=np.int64)

    return OOFNoiseRanking(
        oof_proba=oof_proba,
        y_idx=y_idx,
        pred_idx=pred_idx,
        pred_labels=pred_labels,
        p_pred=p_pred,
        p_given=p_given,
        margin=margin,
        thresholds=thresholds,
        is_suspect=is_suspect,
        ranked_positions=ranked_positions,
        k_folds_used=k_used,
        lower_confidence=lower_conf,
        confidence_note=conf_note,
    )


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


def _compute_suspect_group_concentration(
    train_pd: pd.DataFrame,
    returned_positions: np.ndarray,
    sensitive_columns: list[str],
    n_bins: int = 4,
) -> tuple[str | None, float | None, float | None, float | None]:
    """Measure how strongly returned suspects concentrate inside one sensitive subgroup."""
    n_rows = len(train_pd)
    n_returned = len(returned_positions)
    if n_rows == 0 or n_returned == 0 or not sensitive_columns:
        return None, None, None, None

    returned_mask = np.zeros(n_rows, dtype=bool)
    returned_mask[returned_positions] = True

    best_group: str | None = None
    best_share = 0.0
    best_chance = 0.0
    best_p = 1.0
    best_excess = -1.0

    for col in sensitive_columns:
        if col not in train_pd.columns:
            continue
        arr = train_pd[col].to_numpy()
        valid = ~pd.isna(arr)
        is_num = (
            np.issubdtype(arr.dtype, np.number)
            and not np.issubdtype(arr.dtype, np.bool_)
        )
        if is_num and np.any(valid):
            clean_nums = arr[valid].astype(np.float64)
            if len(np.unique(clean_nums)) > n_bins:
                edges = np.unique(np.quantile(clean_nums, np.linspace(0.0, 1.0, n_bins + 1)))
                if len(edges) >= 2:
                    labels = [
                        f"q{i + 1}[{edges[i]:.4g},{edges[i + 1]:.4g}]"
                        for i in range(len(edges) - 1)
                    ]
                    binned = np.empty(n_rows, dtype=object)
                    binned[:] = None
                    bin_ids = np.searchsorted(edges[1:-1], clean_nums, side="right")
                    binned[valid] = np.array([labels[int(b)] for b in bin_ids], dtype=object)
                    arr = binned
                    valid = ~pd.isna(arr)

        unique_vals = sorted(set(arr[valid].tolist()), key=str)[:20]
        for val in unique_vals:
            g_mask = valid & (arr == val)
            n_g = int(np.sum(g_mask))
            if n_g == 0 or n_g >= n_rows:
                continue
            k_g = int(np.sum(returned_mask & g_mask))
            share = float(k_g / n_returned)
            chance = float(n_g / n_rows)
            p_val = float(binomtest(k_g, n_returned, p=chance, alternative="greater").pvalue)
            excess = share - chance
            if excess > best_excess or (
                abs(excess - best_excess) <= 1e-12 and p_val < best_p
            ):
                best_excess = excess
                best_group = f"{col}={val}"
                best_share = share
                best_chance = chance
                best_p = p_val

    if best_group is None:
        return None, None, None, None
    return best_group, round(best_share, 6), round(best_chance, 6), round(best_p, 8)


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
    ranking = compute_oof_noise_ranking(
        adapter=adapter,
        X_pd=X_pd,
        y_raw=y_raw,
        row_ids=row_ids,
        k_folds=resolved_k,
        chunk_size=chunk_size,
        seed=resolved_seed,
        allow_black_box=True,
    )
    y_idx = ranking.y_idx
    thresholds = ranking.thresholds
    is_suspect = ranking.is_suspect
    ranked_positions = ranking.ranked_positions
    k_used = ranking.k_folds_used
    lower_conf = ranking.lower_confidence
    conf_note = ranking.confidence_note
    n_rows = len(y_idx)

    suspect_positions = np.flatnonzero(is_suspect)
    returned_positions = ranked_positions[:resolved_max_suspects]
    capped_ids = tuple(int(row_ids[pos]) for pos in returned_positions)

    n_bins_conc = app_settings.detector_subgroup_n_bins if app_settings else 4
    conc_group, conc_share, conc_chance, conc_p = _compute_suspect_group_concentration(
        train_pd=train_pd,
        returned_positions=returned_positions,
        sensitive_columns=settings.sensitive_columns,
        n_bins=n_bins_conc,
    )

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
        if conc_group is not None and conc_share is not None and conc_chance is not None and conc_p is not None:
            evidence["suspect_group_concentration"] = conc_share
            evidence["suspect_group_chance_share"] = conc_chance
            evidence["suspect_group_p_value"] = conc_p

        per_class_text = ", ".join(f"{k}: {v:.1%}" for k, v in per_class_rates.items())
        conc_text = (
            f" Top suspect group '{conc_group}': {conc_share:.1%} of suspects vs "
            f"{conc_chance:.1%} chance (p={conc_p:.4g})."
            if conc_group is not None and conc_share is not None and conc_chance is not None and conc_p is not None
            else ""
        )
        base_note = (
            f"Estimated {est_rate:.1%} noisy labels in TRAIN "
            f"({n_suspects}/{n_rows} suspect rows; {confidence_level:.0%} CI "
            f"[{ci.lower:.1%}, {ci.upper:.1%}], threshold {resolved_rate_thr:.1%}). "
            f"Per-class rates: {per_class_text}.{conc_text}"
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
            suspect_concentration_group=conc_group,
            notes=note,
        )

    return NoiseInspectionResult(
        finding=finding,
        estimated_noise_rate=round(est_rate, 6),
        confidence_interval=ci,
        per_class_rates=per_class_rates,
        per_class_thresholds=per_class_thresholds,
        suspect_row_ids=capped_ids,
        suspect_top_group=conc_group,
        suspect_group_concentration=conc_share,
        suspect_group_chance_rate=conc_chance,
        suspect_group_p_value=conc_p,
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
