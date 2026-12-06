"""Subgroup performance-drop detector (TRAIN and VALIDATION only; never VAULT or TEST).

Why the VAULT and TEST isolation rules exist:
    Detectors diagnose where the current model fails so downstream repairs and the
    Smart Chooser can decide what to fix. Reading VAULT or TEST rows here would leak
    held-out evaluation data into repair selection and inflate reported gains.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import f1_score, recall_score

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.detectors._shared import (
    ensure_public_manifest,
    resolve_feature_columns,
    scan_public_split_lazy,
    validate_public_overrides,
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


class GroupEvaluation(BaseModel):
    """Evaluation summary for one sensitive subgroup on VALIDATION."""

    model_config = ConfigDict(frozen=True)

    group_key: str
    column: str
    value: str
    status: Literal["flagged", "ok", "too small to judge", "dropped by cap"]
    val_size: int = Field(ge=0)
    train_size: int = Field(ge=0)
    accuracy: float | None = None
    macro_f1: float | None = None
    macro_recall: float | None = None
    gap_to_overall: float | None = None
    confidence_interval: ConfidenceInterval | None = None


class SubgroupInspectionResult(BaseModel):
    """Full subgroup inspection output including unflagged, capped, and too-small groups."""

    model_config = ConfigDict(frozen=True)

    findings: tuple[Finding, ...] = ()
    group_evaluations: dict[str, GroupEvaluation] = Field(default_factory=dict)
    too_small_groups: dict[str, str] = Field(default_factory=dict)
    overall_metrics: dict[str, float] = Field(default_factory=dict)
    train_group_counts: dict[str, int] = Field(default_factory=dict)
    n_groups_eligible: int = Field(default=0, ge=0)
    n_groups_tested: int = Field(default=0, ge=0)
    n_groups_dropped_by_cap: int = Field(default=0, ge=0)
    bootstrap_resamples_used: int = Field(default=0, ge=0)
    dropped_groups: tuple[str, ...] = ()
    binned_columns: tuple[str, ...] = ()
    used_sampling: bool = False

    @property
    def primary_finding(self) -> Finding | None:
        """Return the highest-severity Finding if any subgroup was flagged."""
        return self.findings[0] if self.findings else None


@dataclass(frozen=True)
class _CandidateGroup:
    group_key: str
    columns: tuple[str, ...]
    col_label: str
    value_label: str
    val_mask: np.ndarray
    val_size: int
    train_size: int
    val_accuracy: float = 0.0


def _select_validation_row_ids(
    pub: PublicSplitManifest,
    overrides: dict[SplitName, Path],
    sensitive_columns: Sequence[str],
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray | None, bool]:
    """Return sorted row_ids to keep when VALIDATION exceeds `max_rows` (stratified by group)."""
    lf = scan_public_split_lazy(
        pub,
        SplitName.VALIDATION,
        overrides,
        columns=[ROW_ID_COL, *sensitive_columns],
    )
    meta_df = lf.sort(ROW_ID_COL).collect(engine="streaming")
    total = meta_df.height
    if total <= max_rows:
        return None, False

    rng = np.random.default_rng(seed)
    all_ids = meta_df[ROW_ID_COL].to_numpy()
    if not sensitive_columns:
        chosen = rng.choice(all_ids, size=max_rows, replace=False)
        chosen.sort()
        return chosen, True

    strat_col = sensitive_columns[0]
    if meta_df[strat_col].dtype.is_numeric() and meta_df[strat_col].n_unique() > 50:
        chosen = rng.choice(all_ids, size=max_rows, replace=False)
        chosen.sort()
        return chosen, True

    chosen_parts: list[np.ndarray] = []
    grouped = meta_df.partition_by(strat_col, as_dict=True, maintain_order=True)
    for _, grp in sorted(grouped.items(), key=lambda kv: str(kv[0])):
        grp_ids = grp[ROW_ID_COL].to_numpy()
        take = max(1, round(max_rows * len(grp_ids) / total))
        take = min(take, len(grp_ids))
        chosen_parts.append(rng.choice(grp_ids, size=take, replace=False))
    chosen = np.concatenate(chosen_parts)
    if len(chosen) > max_rows:
        chosen = rng.choice(chosen, size=max_rows, replace=False)
    chosen.sort()
    return chosen, True


def _predict_validation_outcomes(
    adapter: ModelAdapter,
    pub: PublicSplitManifest,
    overrides: dict[SplitName, Path],
    settings: DatasetSettings,
    sample_rows: int,
    chunk_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], bool]:
    """Stream VALIDATION in chunks and predict using `adapter.predict_proba` only."""
    chosen_ids, used_sampling = _select_validation_row_ids(
        pub, overrides, settings.sensitive_columns, sample_rows, seed
    )
    val_lf = scan_public_split_lazy(pub, SplitName.VALIDATION, overrides).sort(ROW_ID_COL)
    if chosen_ids is not None:
        ids_lf = pl.DataFrame({ROW_ID_COL: pl.Series(chosen_ids)}).lazy()
        val_lf = val_lf.join(ids_lf, on=ROW_ID_COL, how="inner").sort(ROW_ID_COL)

    val_df = val_lf.collect(engine="streaming")
    feature_cols = resolve_feature_columns(val_df.columns, adapter, settings)

    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []
    sens_parts: dict[str, list[np.ndarray]] = {c: [] for c in settings.sensitive_columns}
    classes = adapter.classes_

    for start in range(0, val_df.height, chunk_size):
        chunk_pd: pd.DataFrame = val_df.slice(start, chunk_size).to_pandas()
        proba = adapter.predict_proba(chunk_pd[feature_cols])
        pred_idx = np.argmax(proba, axis=1)
        y_pred_chunk = classes[pred_idx]
        y_true_chunk = chunk_pd[settings.target_column].to_numpy()

        y_true_parts.append(y_true_chunk)
        y_pred_parts.append(y_pred_chunk)
        for col in settings.sensitive_columns:
            sens_parts[col].append(chunk_pd[col].to_numpy())

    if not y_true_parts:
        raise ValueError("VALIDATION split is empty; cannot evaluate subgroups.")

    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    sens_arrays = {col: np.concatenate(parts) for col, parts in sens_parts.items()}
    return y_true, y_pred, sens_arrays, used_sampling


def _load_train_sensitive_arrays(
    pub: PublicSplitManifest,
    overrides: dict[SplitName, Path],
    sensitive_columns: Sequence[str],
) -> dict[str, np.ndarray]:
    if not sensitive_columns:
        return {}
    lf = scan_public_split_lazy(pub, SplitName.TRAIN, overrides, columns=list(sensitive_columns))
    df_pd = lf.collect(engine="streaming").to_pandas()
    return {col: df_pd[col].to_numpy() for col in sensitive_columns}


def _assign_quantile_bins(
    arr: np.ndarray,
    interior_edges: np.ndarray,
    labels: list[str],
) -> np.ndarray:
    """Map numeric array values into precomputed quantile interval labels (preserving nulls)."""
    out = np.empty(len(arr), dtype=object)
    out[:] = None
    valid = ~pd.isna(arr)
    if np.any(valid):
        nums = arr[valid].astype(np.float64)
        bin_ids = np.searchsorted(interior_edges, nums, side="right")
        out[valid] = np.array([labels[int(b)] for b in bin_ids], dtype=object)
    return out


def _prepare_binned_sensitive_arrays(
    train_sens: dict[str, np.ndarray],
    val_sens: dict[str, np.ndarray],
    sensitive_columns: Sequence[str],
    n_bins: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], tuple[str, ...]]:
    """Bin continuous numeric sensitive columns into TRAIN quantile bins; keep categoricals intact."""
    out_train: dict[str, np.ndarray] = {}
    out_val: dict[str, np.ndarray] = {}
    binned_cols: list[str] = []

    for col in sensitive_columns:
        tr_arr = train_sens.get(col, np.empty(0, dtype=object))
        va_arr = val_sens[col]
        is_num = (
            len(va_arr) > 0
            and np.issubdtype(va_arr.dtype, np.number)
            and not np.issubdtype(va_arr.dtype, np.bool_)
        )
        if not is_num:
            out_train[col] = tr_arr
            out_val[col] = va_arr
            continue

        ref_arr = tr_arr if len(tr_arr) > 0 else va_arr
        ref_clean = ref_arr[~pd.isna(ref_arr)].astype(np.float64)
        if len(np.unique(ref_clean)) <= n_bins:
            out_train[col] = tr_arr
            out_val[col] = va_arr
            continue

        edges = np.unique(np.quantile(ref_clean, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            out_train[col] = tr_arr
            out_val[col] = va_arr
            continue

        labels = [f"q{i + 1}[{edges[i]:.4g},{edges[i + 1]:.4g}]" for i in range(len(edges) - 1)]
        interior = edges[1:-1]
        out_train[col] = _assign_quantile_bins(tr_arr, interior, labels)
        out_val[col] = _assign_quantile_bins(va_arr, interior, labels)
        binned_cols.append(col)

    return out_train, out_val, tuple(binned_cols)


def _bootstrap_accuracy_gap_ci(
    correct_group: np.ndarray,
    correct_rest: np.ndarray,
    n_resamples: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> tuple[float, ConfidenceInterval]:
    """Stratified bootstrap CI for `gap = overall_accuracy - group_accuracy`."""
    n_g = len(correct_group)
    n_r = len(correct_rest)
    n_total = n_g + n_r
    p_g = float(np.mean(correct_group))
    if n_r == 0:
        return 0.0, ConfidenceInterval(lower=0.0, upper=0.0, level=confidence_level)

    p_r = float(np.mean(correct_rest))
    weight_r = n_r / n_total
    gap = weight_r * (p_r - p_g)

    boot_g = rng.binomial(n_g, p_g, size=n_resamples) / n_g
    boot_r = rng.binomial(n_r, p_r, size=n_resamples) / n_r
    boot_gaps = weight_r * (boot_r - boot_g)

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(boot_gaps, alpha / 2.0))
    ci_high = float(np.quantile(boot_gaps, 1.0 - alpha / 2.0))
    ci_low = min(ci_low, gap)
    ci_high = max(ci_high, gap)
    return gap, ConfidenceInterval(lower=ci_low, upper=ci_high, level=confidence_level)


def _group_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    all_labels: Sequence[object],
) -> tuple[float, float, float]:
    acc = float(np.mean(y_true == y_pred))
    labels_present = [lbl for lbl in all_labels if np.any(y_true == lbl) or np.any(y_pred == lbl)]
    if not labels_present:
        return acc, 0.0, 0.0
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels_present, average="macro", zero_division=0))
    macro_rec = float(
        recall_score(y_true, y_pred, labels=labels_present, average="macro", zero_division=0)
    )
    return acc, macro_f1, macro_rec


def inspect_subgroups(
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    *,
    app_settings: AppSettings | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    min_group_size: int | None = None,
    gap_threshold: float | None = None,
    max_groups: int | None = None,
    n_bins: int | None = None,
    pairwise: bool | None = None,
    bootstrap_resamples: int | None = None,
    max_bootstrap_resamples: int | None = None,
    sample_rows: int | None = None,
    confidence_level: float = 0.95,
    chunk_size: int = 10_000,
    seed: int | None = None,
) -> SubgroupInspectionResult:
    """Evaluate per-group accuracy/F1/recall on VALIDATION (plus TRAIN group sizes).

    Never reads VAULT or TEST splits. Works on binary and multiclass targets for
    both BLACK_BOX and REFITTABLE adapters using `predict_proba` only.
    """
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    resolved_min_size = (
        min_group_size
        if min_group_size is not None
        else (app_settings.detector_min_group_size if app_settings else 30)
    )
    resolved_gap_thr = (
        gap_threshold
        if gap_threshold is not None
        else (app_settings.detector_subgroup_gap_threshold if app_settings else 0.05)
    )
    resolved_max_groups = (
        max_groups
        if max_groups is not None
        else (app_settings.detector_max_groups if app_settings else 20)
    )
    resolved_n_bins = (
        n_bins
        if n_bins is not None
        else (app_settings.detector_subgroup_n_bins if app_settings else 4)
    )
    resolved_pairwise = (
        pairwise
        if pairwise is not None
        else (app_settings.detector_subgroup_pairwise if app_settings else False)
    )
    resolved_boot = (
        bootstrap_resamples
        if bootstrap_resamples is not None
        else (app_settings.verifier_bootstrap_resamples if app_settings else 200)
    )
    resolved_max_resamples = (
        max_bootstrap_resamples
        if max_bootstrap_resamples is not None
        else (app_settings.detector_subgroup_max_resamples if app_settings else 2000)
    )
    resolved_sample = (
        sample_rows
        if sample_rows is not None
        else (app_settings.detector_sample_rows if app_settings else 20_000)
    )
    resolved_seed = seed if seed is not None else (app_settings.random_seed if app_settings else 42)

    pub = ensure_public_manifest(manifest)
    overrides = validate_public_overrides(split_parquet_overrides, "Subgroup detector")
    if not settings.sensitive_columns:
        return SubgroupInspectionResult()

    raw_train_sens = _load_train_sensitive_arrays(pub, overrides, settings.sensitive_columns)
    y_true, y_pred, raw_val_sens, used_sampling = _predict_validation_outcomes(
        adapter=adapter,
        pub=pub,
        overrides=overrides,
        settings=settings,
        sample_rows=resolved_sample,
        chunk_size=chunk_size,
        seed=resolved_seed,
    )
    train_sens, val_sens, binned_cols = _prepare_binned_sensitive_arrays(
        raw_train_sens, raw_val_sens, settings.sensitive_columns, resolved_n_bins
    )

    all_labels = list(adapter.classes_)
    overall_acc, overall_f1, overall_rec = _group_classification_metrics(y_true, y_pred, all_labels)
    correct = (y_true == y_pred).astype(np.float64)
    n_val = len(y_true)
    n_train = len(next(iter(raw_train_sens.values()))) if raw_train_sens else 0
    underrep_thr = (
        float(app_settings.detector_subgroup_underrep_ratio)
        if app_settings is not None
        else 0.50
    )
    overall_metrics: dict[str, float] = {
        "accuracy": round(overall_acc, 6),
        "macro_f1": round(overall_f1, 6),
        "macro_recall": round(overall_rec, 6),
        "n_val_rows": float(n_val),
    }

    # Build single-column candidate groups (and optional pairwise combinations).
    train_counts: dict[str, int] = {}
    single_by_col: dict[str, list[_CandidateGroup]] = {}
    all_candidates: list[_CandidateGroup] = []

    for col in settings.sensitive_columns:
        va_vals = val_sens[col]
        va_valid = ~pd.isna(va_vals)
        tr_vals = train_sens.get(col, np.empty(0, dtype=object))
        tr_valid = ~pd.isna(tr_vals) if len(tr_vals) > 0 else np.empty(0, dtype=bool)
        unique_vals = sorted(set(va_vals[va_valid].tolist()), key=str)
        col_list: list[_CandidateGroup] = []
        for val in unique_vals:
            va_mask = va_valid & (va_vals == val)
            tr_size = int(np.sum(tr_valid & (tr_vals == val))) if len(tr_vals) > 0 else 0
            key = f"{col}={val}"
            train_counts[key] = tr_size
            cand = _CandidateGroup(
                group_key=key,
                columns=(col,),
                col_label=col,
                value_label=str(val),
                val_mask=va_mask,
                val_size=int(np.sum(va_mask)),
                train_size=tr_size,
            )
            col_list.append(cand)
            all_candidates.append(cand)
        single_by_col[col] = col_list

    if resolved_pairwise and len(settings.sensitive_columns) >= 2:
        for col_a, col_b in itertools.combinations(settings.sensitive_columns, 2):
            large_a = [c for c in single_by_col[col_a] if c.val_size >= resolved_min_size]
            large_b = [c for c in single_by_col[col_b] if c.val_size >= resolved_min_size]
            for ca in large_a:
                for cb in large_b:
                    pair_mask = ca.val_mask & cb.val_mask
                    pair_val_size = int(np.sum(pair_mask))
                    if pair_val_size == 0:
                        continue
                    pair_key = f"{ca.group_key} & {cb.group_key}"
                    all_candidates.append(
                        _CandidateGroup(
                            group_key=pair_key,
                            columns=(col_a, col_b),
                            col_label=f"{col_a} & {col_b}",
                            value_label=f"{ca.value_label} & {cb.value_label}",
                            val_mask=pair_mask,
                            val_size=pair_val_size,
                            train_size=min(ca.train_size, cb.train_size),
                        )
                    )

    undersized = [c for c in all_candidates if c.val_size < resolved_min_size]
    eligible = [
        _CandidateGroup(
            group_key=c.group_key,
            columns=c.columns,
            col_label=c.col_label,
            value_label=c.value_label,
            val_mask=c.val_mask,
            val_size=c.val_size,
            train_size=c.train_size,
            val_accuracy=float(np.mean(correct[c.val_mask])),
        )
        for c in all_candidates
        if c.val_size >= resolved_min_size
    ]
    # Keep groups with lowest validation accuracy when exceeding detector_max_groups,
    # but apply Bonferroni across ALL eligible groups before the cap (no look-elsewhere bias).
    eligible.sort(key=lambda c: (c.val_accuracy, -c.val_size, c.group_key))
    n_eligible = len(eligible)
    tested_candidates = eligible[:resolved_max_groups]
    dropped_candidates = eligible[resolved_max_groups:]
    n_tested = len(tested_candidates)
    n_dropped = len(dropped_candidates)

    adj_level = (
        1.0 - (1.0 - confidence_level) / n_eligible
        if n_eligible > 1
        else confidence_level
    )
    adj_level = min(adj_level, 0.99999)

    alpha_base = 1.0 - confidence_level
    tail_min = math.ceil(5.0 * max(1, n_eligible) / max(alpha_base, 1e-9))
    effective_resamples = min(resolved_max_resamples, max(resolved_boot, tail_min))

    rng = np.random.default_rng(resolved_seed)
    group_evals: dict[str, GroupEvaluation] = {}
    too_small: dict[str, str] = {}
    findings: list[Finding] = []

    for c in undersized:
        too_small[c.group_key] = "too small to judge"
        group_evals[c.group_key] = GroupEvaluation(
            group_key=c.group_key,
            column=c.col_label,
            value=c.value_label,
            status="too small to judge",
            val_size=c.val_size,
            train_size=c.train_size,
        )

    for c in dropped_candidates:
        group_evals[c.group_key] = GroupEvaluation(
            group_key=c.group_key,
            column=c.col_label,
            value=c.value_label,
            status="dropped by cap",
            val_size=c.val_size,
            train_size=c.train_size,
            accuracy=round(c.val_accuracy, 6),
        )

    for c in tested_candidates:
        g_acc, g_f1, g_rec = _group_classification_metrics(
            y_true[c.val_mask], y_pred[c.val_mask], all_labels
        )
        gap, ci = _bootstrap_accuracy_gap_ci(
            correct_group=correct[c.val_mask],
            correct_rest=correct[~c.val_mask],
            n_resamples=effective_resamples,
            confidence_level=adj_level,
            rng=rng,
        )

        flagged = gap > resolved_gap_thr and ci.lower > 0.0
        status: Literal["flagged", "ok"] = "flagged" if flagged else "ok"
        group_evals[c.group_key] = GroupEvaluation(
            group_key=c.group_key,
            column=c.col_label,
            value=c.value_label,
            status=status,
            val_size=c.val_size,
            train_size=c.train_size,
            accuracy=round(g_acc, 6),
            macro_f1=round(g_f1, 6),
            macro_recall=round(g_rec, 6),
            gap_to_overall=round(gap, 6),
            confidence_interval=ci,
        )

        if flagged:
            train_share = float(c.train_size) / float(n_train) if n_train > 0 else 0.0
            val_share = float(c.val_size) / float(n_val) if n_val > 0 else 0.0
            rep_ratio = float(train_share / val_share) if val_share > 0.0 else 1.0
            is_underrep = n_train > 0 and rep_ratio < underrep_thr
            severity = float(min(1.0, max(0.0, gap / max(overall_acc, 1e-6))))
            underrep_note = (
                f" Group is underrepresented in training "
                f"(train share {train_share:.1%} vs validation share {val_share:.1%}, "
                f"ratio {rep_ratio:.2f} < {underrep_thr:.2f})."
                if is_underrep
                else ""
            )
            note = (
                f"Subgroup '{c.group_key}' ({c.val_size} validation rows) has accuracy {g_acc:.1%} "
                f"compared to overall accuracy {overall_acc:.1%}, a drop of {gap:.1%} "
                f"({adj_level:.2%} Bonferroni CI [{ci.lower:.1%}, {ci.upper:.1%}] over "
                f"{n_eligible} eligible / {n_tested} tested groups, {n_dropped} dropped by cap, "
                f"threshold {resolved_gap_thr:.1%}).{underrep_note}"
            )
            findings.append(
                Finding(
                    failure_type=FailureType.SUBGROUP_DROP,
                    affected_group=c.group_key,
                    affected_columns=c.columns,
                    evidence_numbers={
                        "metric_gap": round(gap, 6),
                        "gap": round(gap, 6),
                        "overall_accuracy": round(overall_acc, 6),
                        "group_accuracy": round(g_acc, 6),
                        "overall_macro_f1": round(overall_f1, 6),
                        "group_macro_f1": round(g_f1, 6),
                        "overall_macro_recall": round(overall_rec, 6),
                        "group_macro_recall": round(g_rec, 6),
                        "group_size": float(c.val_size),
                        "train_group_size": float(c.train_size),
                        "train_share": round(train_share, 6),
                        "val_share": round(val_share, 6),
                        "representation_ratio": round(rep_ratio, 6),
                        "underrepresented_in_training": 1.0 if is_underrep else 0.0,
                        "underrep_ratio_threshold": float(underrep_thr),
                        "threshold": float(resolved_gap_thr),
                        "n_groups_eligible": float(n_eligible),
                        "n_groups_tested": float(n_tested),
                        "n_groups_dropped_by_cap": float(n_dropped),
                        "bootstrap_resamples_used": float(effective_resamples),
                    },
                    severity=round(severity, 6),
                    sample_size=c.val_size,
                    confidence_interval=ci,
                    used_sampling=used_sampling,
                    notes=note,
                )
            )

    findings.sort(key=lambda f: f.severity, reverse=True)
    return SubgroupInspectionResult(
        findings=tuple(findings),
        group_evaluations=group_evals,
        too_small_groups=too_small,
        overall_metrics=overall_metrics,
        train_group_counts=train_counts,
        n_groups_eligible=n_eligible,
        n_groups_tested=n_tested,
        n_groups_dropped_by_cap=n_dropped,
        bootstrap_resamples_used=effective_resamples,
        dropped_groups=tuple(c.group_key for c in dropped_candidates),
        binned_columns=binned_cols,
        used_sampling=used_sampling,
    )


def detect_subgroup_drop(
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    *,
    app_settings: AppSettings | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    min_group_size: int | None = None,
    gap_threshold: float | None = None,
    max_groups: int | None = None,
    n_bins: int | None = None,
    pairwise: bool | None = None,
    bootstrap_resamples: int | None = None,
    max_bootstrap_resamples: int | None = None,
    sample_rows: int | None = None,
    confidence_level: float = 0.95,
    chunk_size: int = 10_000,
    seed: int | None = None,
) -> Finding | None:
    """Detect significant subgroup performance drops on VALIDATION and return top Finding."""
    report = inspect_subgroups(
        adapter=adapter,
        manifest=manifest,
        settings=settings,
        app_settings=app_settings,
        split_parquet_overrides=split_parquet_overrides,
        min_group_size=min_group_size,
        gap_threshold=gap_threshold,
        max_groups=max_groups,
        n_bins=n_bins,
        pairwise=pairwise,
        bootstrap_resamples=bootstrap_resamples,
        max_bootstrap_resamples=max_bootstrap_resamples,
        sample_rows=sample_rows,
        confidence_level=confidence_level,
        chunk_size=chunk_size,
        seed=seed,
    )
    return report.primary_finding
