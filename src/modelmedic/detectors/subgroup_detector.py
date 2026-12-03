"""Subgroup performance-drop detector (TRAIN and VALIDATION only; never VAULT or TEST).

Why the VAULT and TEST isolation rules exist:
    Detectors diagnose where the current model fails so downstream repairs and the
    Smart Chooser can decide what to fix. Reading VAULT or TEST rows here would leak
    held-out evaluation data into repair selection and inflate reported gains.
"""

from __future__ import annotations

from collections.abc import Sequence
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
from modelmedic.data.splits import to_public_manifest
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
    status: Literal["flagged", "ok", "too small to judge"]
    val_size: int = Field(ge=0)
    train_size: int = Field(ge=0)
    accuracy: float | None = None
    macro_f1: float | None = None
    macro_recall: float | None = None
    gap_to_overall: float | None = None
    confidence_interval: ConfidenceInterval | None = None


class SubgroupInspectionResult(BaseModel):
    """Full subgroup inspection output including unflagged and too-small groups."""

    model_config = ConfigDict(frozen=True)

    findings: tuple[Finding, ...] = ()
    group_evaluations: dict[str, GroupEvaluation] = Field(default_factory=dict)
    too_small_groups: dict[str, str] = Field(default_factory=dict)
    overall_metrics: dict[str, float] = Field(default_factory=dict)
    train_group_counts: dict[str, int] = Field(default_factory=dict)
    used_sampling: bool = False

    @property
    def primary_finding(self) -> Finding | None:
        """Return the highest-severity Finding if any subgroup was flagged."""
        return self.findings[0] if self.findings else None


def _ensure_public(manifest: SplitManifest | PublicSplitManifest) -> PublicSplitManifest:
    if isinstance(manifest, SplitManifest):
        return to_public_manifest(manifest)
    return manifest


def _validate_public_overrides(
    overrides: dict[SplitName, Path] | None,
) -> dict[SplitName, Path]:
    if not overrides:
        return {}
    forbidden = set(overrides.keys()) - {SplitName.TRAIN, SplitName.VALIDATION}
    if forbidden:
        raise ValueError(
            f"Subgroup detector only accepts TRAIN or VALIDATION overrides, got {sorted(forbidden)}."
        )
    return overrides


def _scan_split_lazy(
    pub: PublicSplitManifest,
    split_name: SplitName,
    overrides: dict[SplitName, Path],
    columns: Sequence[str] | None = None,
) -> pl.LazyFrame:
    """Lazily read TRAIN or VALIDATION only; refuses VAULT and TEST."""
    if split_name not in {SplitName.TRAIN, SplitName.VALIDATION}:
        raise ValueError(f"Subgroup detector may only read TRAIN or VALIDATION, got {split_name}.")

    if split_name in overrides:
        lf = pl.scan_parquet(overrides[split_name])
    else:
        idx_path = pub.train_idx_path if split_name == SplitName.TRAIN else pub.val_idx_path
        idx_lf = pl.scan_parquet(idx_path).select(ROW_ID_COL)
        lf = pl.scan_parquet(pub.parquet_path).join(idx_lf, on=ROW_ID_COL, how="inner")

    if columns is not None:
        lf = lf.select(list(dict.fromkeys(columns)))
    return lf


def _count_train_groups(
    pub: PublicSplitManifest,
    overrides: dict[SplitName, Path],
    sensitive_columns: Sequence[str],
) -> dict[str, int]:
    """Count rows per sensitive subgroup in TRAIN without reading feature or VAULT/TEST data."""
    if not sensitive_columns:
        return {}
    lf = _scan_split_lazy(pub, SplitName.TRAIN, overrides, columns=list(sensitive_columns))
    counts: dict[str, int] = {}
    for col in sensitive_columns:
        grouped = (
            lf.filter(pl.col(col).is_not_null())
            .group_by(col)
            .len()
            .collect(engine="streaming")
        )
        for row in grouped.iter_rows(named=True):
            counts[f"{col}={row[col]}"] = int(row["len"])
    return counts


def _select_validation_row_ids(
    pub: PublicSplitManifest,
    overrides: dict[SplitName, Path],
    sensitive_columns: Sequence[str],
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray | None, bool]:
    """Return sorted row_ids to keep when VALIDATION exceeds `max_rows` (stratified by group)."""
    lf = _scan_split_lazy(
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


def _feature_columns(
    schema_cols: Sequence[str],
    adapter: ModelAdapter,
    settings: DatasetSettings,
) -> list[str]:
    if adapter.feature_names is not None:
        return list(adapter.feature_names)
    excluded = {ROW_ID_COL, settings.target_column}
    if settings.id_column:
        excluded.add(settings.id_column)
    cols = [c for c in schema_cols if c not in excluded]
    if len(cols) != adapter.n_features:
        no_sens = [c for c in cols if c not in set(settings.sensitive_columns)]
        if len(no_sens) == adapter.n_features:
            return no_sens
    return cols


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
    val_lf = _scan_split_lazy(pub, SplitName.VALIDATION, overrides).sort(ROW_ID_COL)
    if chosen_ids is not None:
        ids_lf = pl.DataFrame({ROW_ID_COL: pl.Series(chosen_ids)}).lazy()
        val_lf = val_lf.join(ids_lf, on=ROW_ID_COL, how="inner").sort(ROW_ID_COL)

    val_df = val_lf.collect(engine="streaming")
    feature_cols = _feature_columns(val_df.columns, adapter, settings)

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
    bootstrap_resamples: int | None = None,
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
    resolved_seed = seed if seed is not None else (app_settings.random_seed if app_settings else 42)

    pub = _ensure_public(manifest)
    overrides = _validate_public_overrides(split_parquet_overrides)
    if not settings.sensitive_columns:
        return SubgroupInspectionResult()

    train_counts = _count_train_groups(pub, overrides, settings.sensitive_columns)
    y_true, y_pred, sens_arrays, used_sampling = _predict_validation_outcomes(
        adapter=adapter,
        pub=pub,
        overrides=overrides,
        settings=settings,
        sample_rows=resolved_sample,
        chunk_size=chunk_size,
        seed=resolved_seed,
    )

    all_labels = list(adapter.classes_)
    overall_acc, overall_f1, overall_rec = _group_classification_metrics(y_true, y_pred, all_labels)
    correct = (y_true == y_pred).astype(np.float64)
    n_val = len(y_true)
    overall_metrics: dict[str, float] = {
        "accuracy": round(overall_acc, 6),
        "macro_f1": round(overall_f1, 6),
        "macro_recall": round(overall_rec, 6),
        "n_val_rows": float(n_val),
    }

    # Collect candidate groups across sensitive columns, capping per-run evaluated groups cleanly.
    candidates: list[tuple[str, object, np.ndarray, int]] = []
    for col in settings.sensitive_columns:
        col_vals = sens_arrays[col]
        valid_mask = ~pd.isna(col_vals)
        unique_vals = sorted(set(col_vals[valid_mask].tolist()), key=str)
        per_col = [(val, (col_vals == val) & valid_mask) for val in unique_vals]
        per_col.sort(key=lambda item: (-int(np.sum(item[1])), str(item[0])))
        for val, mask in per_col[:resolved_max_groups]:
            candidates.append((col, val, mask, int(np.sum(mask))))

    # Bonferroni adjustment across testable groups (those >= min_group_size) controls false positives.
    n_testable = sum(1 for _, _, _, sz in candidates if sz >= resolved_min_size)
    adj_level = (
        1.0 - (1.0 - confidence_level) / n_testable
        if n_testable > 1
        else confidence_level
    )
    adj_level = min(adj_level, 0.9999)

    rng = np.random.default_rng(resolved_seed)
    group_evals: dict[str, GroupEvaluation] = {}
    too_small: dict[str, str] = {}
    findings: list[Finding] = []

    for col, val, mask, val_size in candidates:
        group_key = f"{col}={val}"
        train_size = train_counts.get(group_key, 0)
        if val_size < resolved_min_size:
            too_small[group_key] = "too small to judge"
            group_evals[group_key] = GroupEvaluation(
                group_key=group_key,
                column=col,
                value=str(val),
                status="too small to judge",
                val_size=val_size,
                train_size=train_size,
            )
            continue

        g_acc, g_f1, g_rec = _group_classification_metrics(y_true[mask], y_pred[mask], all_labels)
        gap, ci = _bootstrap_accuracy_gap_ci(
            correct_group=correct[mask],
            correct_rest=correct[~mask],
            n_resamples=resolved_boot,
            confidence_level=adj_level,
            rng=rng,
        )

        flagged = gap > resolved_gap_thr and ci.lower > 0.0
        status: Literal["flagged", "ok"] = "flagged" if flagged else "ok"
        group_evals[group_key] = GroupEvaluation(
            group_key=group_key,
            column=col,
            value=str(val),
            status=status,
            val_size=val_size,
            train_size=train_size,
            accuracy=round(g_acc, 6),
            macro_f1=round(g_f1, 6),
            macro_recall=round(g_rec, 6),
            gap_to_overall=round(gap, 6),
            confidence_interval=ci,
        )

        if flagged:
            severity = float(min(1.0, max(0.0, gap / max(overall_acc, 1e-6))))
            note = (
                f"Subgroup '{group_key}' ({val_size} validation rows) has accuracy {g_acc:.1%} "
                f"compared to overall accuracy {overall_acc:.1%}, a drop of {gap:.1%} "
                f"({adj_level:.1%} CI [{ci.lower:.1%}, {ci.upper:.1%}], threshold {resolved_gap_thr:.1%})."
            )
            findings.append(
                Finding(
                    failure_type=FailureType.SUBGROUP_DROP,
                    affected_group=group_key,
                    affected_columns=(col,),
                    evidence_numbers={
                        "metric_gap": round(gap, 6),
                        "gap": round(gap, 6),
                        "overall_accuracy": round(overall_acc, 6),
                        "group_accuracy": round(g_acc, 6),
                        "overall_macro_f1": round(overall_f1, 6),
                        "group_macro_f1": round(g_f1, 6),
                        "overall_macro_recall": round(overall_rec, 6),
                        "group_macro_recall": round(g_rec, 6),
                        "group_size": float(val_size),
                        "train_group_size": float(train_size),
                        "threshold": float(resolved_gap_thr),
                    },
                    severity=round(severity, 6),
                    sample_size=val_size,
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
    bootstrap_resamples: int | None = None,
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
        bootstrap_resamples=bootstrap_resamples,
        sample_rows=sample_rows,
        confidence_level=confidence_level,
        chunk_size=chunk_size,
        seed=seed,
    )
    return report.primary_finding
