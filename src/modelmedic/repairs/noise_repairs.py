"""Noise and label-cleaning repairs operating strictly on TRAIN and scoring on VALIDATION.

Suspect ranking policy:
    `noise_detector.inspect_noisy_labels` caps `Finding.suspect_row_ids` at
    `detector_noise_max_suspects`. Repairs NEVER rely on that capped list; instead,
    every C3 repair recomputes the full, uncapped k-fold out-of-fold confident-learning
    ranking directly on TRAIN clones via the shared `compute_oof_noise_ranking` helper
    in `modelmedic.detectors.noise_detector` (and uses `Finding`/`Diagnosis` only for
    optional subgroup context).

Isolation guarantees:
    Reads ONLY TRAIN and VALIDATION via `PublicSplitManifest` and `data.sampler`.
    Held-out evaluation splits are never loaded or referenced, original adapters are
    only cloned (`clone_unfitted()`), and modified training sets are always written to
    new Parquet files containing `_mm_row_id` without touching original data files.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.detectors.noise_detector import OOFNoiseRanking, compute_oof_noise_ranking
from modelmedic.repairs.base import (
    BaseRepair,
    compute_classification_metrics,
    configure_cloned_adapter,
    load_repair_splits,
    resolve_feature_columns,
    resolve_runtime_budget,
    supports_sample_weight,
)
from modelmedic.repairs.registry import register_repair
from modelmedic.repairs.subgroup_repairs import (
    _evaluate_validation_comparison,
    _group_mask_from_key,
    _prepare_binned_sensitive_maps,
)
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    Diagnosis,
    FailureType,
    Finding,
    PublicSplitManifest,
    RepairResult,
    RepairStatus,
    SplitManifest,
    SplitName,
)


def _extract_optional_subgroup_key(
    target_group: str | None,
    finding: Finding | None,
    diagnosis: Diagnosis | None,
) -> str | None:
    if target_group and target_group.strip():
        return target_group.strip()
    if finding is not None and finding.failure_type == FailureType.SUBGROUP_DROP and finding.affected_group:
        return finding.affected_group
    if diagnosis is not None:
        for item in diagnosis.findings:
            if item.failure_type == FailureType.SUBGROUP_DROP and item.affected_group:
                return item.affected_group
    return None


def _resolve_repair_out_dir(
    manifest: SplitManifest | PublicSplitManifest,
    app_settings: AppSettings | None,
    work_dir: Path | None,
) -> Path:
    if work_dir is not None:
        return work_dir
    if app_settings is not None:
        return app_settings.data_dir / "repairs"
    return Path(manifest.parquet_path).parent / "repairs"


def _write_cleaned_train_parquet(
    cleaned_df: pd.DataFrame,
    *,
    out_dir: Path,
    tag: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(tag.encode()).hexdigest()[:12]
    out_path = out_dir / f"{tag.split(':')[0]}_{digest}.parquet"
    pl.from_pandas(cleaned_df).write_parquet(out_path)
    return out_path


def _evaluate_noise_repair_validation(
    *,
    baseline_adapter: ModelAdapter,
    candidate_adapter: ModelAdapter,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    settings: DatasetSettings,
    val_binned: dict[str, np.ndarray],
    target_group_key: str | None,
    app_settings: AppSettings | None,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    max_groups = app_settings.detector_max_groups if app_settings else 20
    if target_group_key is not None:
        val_target_mask = _group_mask_from_key(target_group_key, val_df, val_binned)
        if np.any(val_target_mask):
            return _evaluate_validation_comparison(
                baseline_adapter=baseline_adapter,
                candidate_adapter=candidate_adapter,
                val_df=val_df,
                feature_cols=feature_cols,
                target_col=settings.target_column,
                target_group_key=target_group_key,
                val_target_mask=val_target_mask,
                val_binned=val_binned,
                sensitive_columns=settings.sensitive_columns,
                max_groups=max_groups,
            )

    # Pure noisy_labels path (no subgroup targeted): score overall & per sensitive group cleanly.
    X_val = val_df[list(feature_cols)]
    y_val = val_df[settings.target_column].to_numpy()
    labels = list(baseline_adapter.classes_)

    base_proba = baseline_adapter.predict_proba(X_val)
    cand_proba = candidate_adapter.predict_proba(X_val)
    base_pred = baseline_adapter.classes_[np.argmax(base_proba, axis=1)]
    cand_pred = candidate_adapter.classes_[np.argmax(cand_proba, axis=1)]

    b_acc, b_f1, b_rec = compute_classification_metrics(y_val, base_pred, labels)
    c_acc, c_f1, c_rec = compute_classification_metrics(y_val, cand_pred, labels)

    overall_metrics: dict[str, float] = {
        "accuracy": round(c_acc, 6),
        "macro_f1": round(c_f1, 6),
        "macro_recall": round(c_rec, 6),
        "baseline_accuracy": round(b_acc, 6),
        "baseline_macro_f1": round(b_f1, 6),
        "baseline_macro_recall": round(b_rec, 6),
        "delta_accuracy": round(c_acc - b_acc, 6),
        "delta_macro_f1": round(c_f1 - b_f1, 6),
        "delta_macro_recall": round(c_rec - b_rec, 6),
        "n_val_rows": float(len(y_val)),
    }
    target_metrics = dict(overall_metrics)

    group_rows: list[tuple[float, str, np.ndarray]] = []
    for col in settings.sensitive_columns:
        arr = val_binned[col]
        valid = ~pd.isna(arr)
        for val in sorted(set(arr[valid].tolist()), key=str):
            g_mask = valid & (arr == val)
            if np.any(g_mask):
                g_base = float(np.mean(y_val[g_mask] == base_pred[g_mask]))
                group_rows.append((g_base, f"{col}={val}", g_mask))
    group_rows.sort(key=lambda item: (item[0], item[1]))

    per_group: dict[str, dict[str, float]] = {}
    for _, key, g_mask in group_rows[:max_groups]:
        gb_acc, gb_f1, gb_rec = compute_classification_metrics(y_val[g_mask], base_pred[g_mask], labels)
        gc_acc, gc_f1, gc_rec = compute_classification_metrics(y_val[g_mask], cand_pred[g_mask], labels)
        per_group[key] = {
            "accuracy": round(gc_acc, 6),
            "macro_f1": round(gc_f1, 6),
            "macro_recall": round(gc_rec, 6),
            "baseline_accuracy": round(gb_acc, 6),
            "baseline_macro_f1": round(gb_f1, 6),
            "baseline_macro_recall": round(gb_rec, 6),
            "delta_accuracy": round(gc_acc - gb_acc, 6),
            "val_size": float(int(np.sum(g_mask))),
        }

    return target_metrics, overall_metrics, per_group


def _prepare_noise_context(
    *,
    adapter: ModelAdapter,
    manifest: SplitManifest | PublicSplitManifest,
    settings: DatasetSettings,
    diagnosis: Diagnosis | None,
    finding: Finding | None,
    target_group: str | None,
    split_parquet_overrides: dict[SplitName, Path] | None,
    app_settings: AppSettings | None,
    seed: int | None,
    n_jobs: int | None,
    memory_limit_mb: int | None,
) -> tuple[
    int,
    int,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    np.ndarray,
    OOFNoiseRanking,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    str | None,
    bool,
]:
    resolved_seed, resolved_n_jobs, _, max_rows = resolve_runtime_budget(
        app_settings=app_settings,
        seed=seed,
        n_jobs=n_jobs,
        memory_limit_mb=memory_limit_mb,
    )
    train_df, val_df, used_sampling = load_repair_splits(
        manifest=manifest,
        settings=settings,
        split_parquet_overrides=split_parquet_overrides,
        max_rows=max_rows,
        seed=resolved_seed,
    )
    if train_df.empty or val_df.empty:
        raise ValueError("TRAIN and VALIDATION splits must both be non-empty.")

    feature_cols = resolve_feature_columns(list(train_df.columns), adapter, settings)
    y_train = train_df[settings.target_column].to_numpy()
    if ROW_ID_COL in train_df.columns:
        row_ids = train_df[ROW_ID_COL].astype(int).to_numpy()
    else:
        row_ids = np.arange(len(train_df), dtype=np.int64)
        train_df = train_df.copy()
        train_df[ROW_ID_COL] = row_ids

    k_folds = app_settings.detector_noise_kfold if app_settings else 5
    ranking = compute_oof_noise_ranking(
        adapter=adapter,
        X_pd=train_df[feature_cols],
        y_raw=y_train,
        row_ids=row_ids,
        k_folds=k_folds,
        seed=resolved_seed,
        allow_black_box=False,
    )

    n_bins = app_settings.detector_subgroup_n_bins if app_settings else 4
    tr_binned, va_binned = _prepare_binned_sensitive_maps(
        train_df, val_df, settings.sensitive_columns, n_bins=n_bins
    )
    resolved_group = _extract_optional_subgroup_key(target_group, finding, diagnosis)
    return (
        resolved_seed,
        resolved_n_jobs,
        train_df,
        val_df,
        feature_cols,
        row_ids,
        ranking,
        tr_binned,
        va_binned,
        resolved_group,
        used_sampling,
    )


def _select_class_safe_drop_positions(
    candidate_positions: np.ndarray,
    y_idx: np.ndarray,
    max_to_drop: int,
) -> np.ndarray:
    """Select up to `max_to_drop` positions without emptying any target class in TRAIN."""
    if max_to_drop <= 0 or len(candidate_positions) == 0:
        return np.empty(0, dtype=np.int64)

    class_counts = np.bincount(y_idx).astype(np.int64)
    chosen: list[int] = []
    for pos in candidate_positions.tolist():
        if len(chosen) >= max_to_drop:
            break
        cls_id = int(y_idx[pos])
        if class_counts[cls_id] > 1:
            chosen.append(pos)
            class_counts[cls_id] -= 1
    return np.asarray(chosen, dtype=np.int64)


class DropSuspectLabelsRepair(BaseRepair):
    """Remove top-ranked OOF suspect TRAIN rows up to a capped fraction of TRAIN.

    Recomputes the uncapped OOF ranking via `compute_oof_noise_ranking` rather than
    relying on `Finding.suspect_row_ids` (which detectors cap at `detector_noise_max_suspects`).
    """

    @property
    def name(self) -> str:
        return "drop_suspect_labels"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.NOISY_LABELS, FailureType.SUBGROUP_DROP)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "noise_multiplier": {
                "default": 1.0,
                "type": float,
                "min": 0.1,
                "max": 2.0,
                "levels": (0.5, 1.0),
                "description": "Fraction of OOF-estimated noisy rows to remove (e.g. 0.5x, 1.0x).",
            },
            "max_drop_fraction": {
                "default": 0.10,
                "type": float,
                "min": 0.01,
                "max": 0.90,
                "description": "Maximum fraction of TRAIN rows permitted to be dropped.",
            },
        }

    def apply(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None = None,
        finding: Finding | None = None,
        target_group: str | None = None,
        parameters: dict[str, Any] | None = None,
        split_parquet_overrides: dict[SplitName, Path] | None = None,
        app_settings: AppSettings | None = None,
        work_dir: Path | None = None,
        seed: int | None = None,
        n_jobs: int | None = None,
        memory_limit_mb: int | None = None,
        timeout_sec: float | None = None,
    ) -> RepairResult:
        effective_params = dict(parameters) if parameters else {}
        if app_settings is not None and "max_drop_fraction" not in effective_params:
            effective_params["max_drop_fraction"] = float(app_settings.repair_max_drop_fraction)
        return super().apply(
            adapter,
            manifest,
            settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            parameters=effective_params,
            split_parquet_overrides=split_parquet_overrides,
            app_settings=app_settings,
            work_dir=work_dir,
            seed=seed,
            n_jobs=n_jobs,
            memory_limit_mb=memory_limit_mb,
            timeout_sec=timeout_sec,
        )

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None,
        finding: Finding | None,
        target_group: str | None,
        parameters: dict[str, Any],
        split_parquet_overrides: dict[SplitName, Path] | None,
        app_settings: AppSettings | None,
        work_dir: Path | None,
        seed: int | None,
        n_jobs: int | None,
        memory_limit_mb: int | None,
    ) -> RepairResult:
        t0 = time.perf_counter()
        (
            resolved_seed,
            resolved_n_jobs,
            train_df,
            val_df,
            feature_cols,
            row_ids,
            ranking,
            _,
            va_binned,
            resolved_group,
            used_sampling,
        ) = _prepare_noise_context(
            adapter=adapter,
            manifest=manifest,
            settings=settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            split_parquet_overrides=split_parquet_overrides,
            app_settings=app_settings,
            seed=seed,
            n_jobs=n_jobs,
            memory_limit_mb=memory_limit_mb,
        )

        noise_mult = float(parameters["noise_multiplier"])
        cap_fraction = float(parameters["max_drop_fraction"])
        if app_settings is not None:
            cap_fraction = min(cap_fraction, float(app_settings.repair_max_drop_fraction))

        n_train = len(train_df)
        n_suspects = len(ranking.ranked_positions)
        est_noise_rate = n_suspects / max(1, n_train)

        desired_drop = round(noise_mult * n_suspects)
        cap_drop = int(np.floor(cap_fraction * n_train))
        drop_budget = min(n_suspects, desired_drop, cap_drop)

        drop_pos = _select_class_safe_drop_positions(ranking.ranked_positions, ranking.y_idx, drop_budget)
        keep_mask = np.ones(n_train, dtype=bool)
        if len(drop_pos) > 0:
            keep_mask[drop_pos] = False

        cleaned_df = train_df.iloc[keep_mask].reset_index(drop=True)
        out_dir = _resolve_repair_out_dir(manifest, app_settings, work_dir)
        cleaned_path = _write_cleaned_train_parquet(
            cleaned_df,
            out_dir=out_dir,
            tag=f"drop_suspects:{manifest.dataset_id}:{noise_mult}:{cap_fraction}:{resolved_seed}",
        )

        unfitted = adapter.clone_unfitted()
        configure_cloned_adapter(unfitted, seed=resolved_seed, n_jobs=resolved_n_jobs)
        candidate = unfitted.fit(
            cleaned_df[feature_cols],
            cleaned_df[settings.target_column].to_numpy(),
        )

        target_metrics, overall_metrics, per_group = _evaluate_noise_repair_validation(
            baseline_adapter=adapter,
            candidate_adapter=candidate,
            val_df=val_df,
            feature_cols=feature_cols,
            settings=settings,
            val_binned=va_binned,
            target_group_key=resolved_group,
            app_settings=app_settings,
        )

        n_removed = len(drop_pos)
        frac_removed = n_removed / max(1, n_train)
        removed_ids = [int(row_ids[p]) for p in drop_pos]
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)

        recorded_params = {
            "noise_multiplier": noise_mult,
            "max_drop_fraction": round(cap_fraction, 6),
            "target_group": resolved_group,
            "n_train_before": n_train,
            "n_train_after": len(cleaned_df),
            "n_removed": n_removed,
            "fraction_removed": round(frac_removed, 6),
            "n_relabelled": 0,
            "fraction_relabelled": 0.0,
            "n_downweighted": 0,
            "fraction_downweighted": 0.0,
            "estimated_noise_rate": round(est_noise_rate, 6),
            "n_suspects_total": n_suspects,
            "k_folds_used": ranking.k_folds_used,
            "cleaned_train_path": str(cleaned_path),
            "removed_row_ids": removed_ids,
            "used_sampling": used_sampling,
        }
        what_changed = (
            f"Dropped {n_removed}/{n_train} ({frac_removed:.1%}) top OOF-ranked suspect TRAIN rows "
            f"(multiplier={noise_mult}, cap={cap_fraction:.1%}, est_noise={est_noise_rate:.1%}); "
            f"saved cleaned TRAIN to '{cleaned_path.name}'; "
            f"VALIDATION overall accuracy delta {overall_metrics['delta_accuracy']:+.4f}."
        )
        return RepairResult(
            repair_name=self.name,
            candidate_adapter=candidate,
            target_val_metrics=target_metrics,
            overall_val_metrics=overall_metrics,
            per_group_val_metrics=per_group,
            time_cost_sec=elapsed,
            what_changed=what_changed,
            parameters=recorded_params,
            status=RepairStatus.OK,
            reason="",
        )


class RelabelHighConfRepair(BaseRepair):
    """Replace TRAIN labels with OOF predicted labels only when OOF confidence >= threshold.

    Recomputes full OOF predictions via `compute_oof_noise_ranking` so confidence filtering is
    applied uniformly across all TRAIN rows rather than a capped suspect list.
    """

    @property
    def name(self) -> str:
        return "relabel_high_conf"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.NOISY_LABELS, FailureType.SUBGROUP_DROP)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "conf_threshold": {
                "default": 0.90,
                "type": float,
                "min": 0.55,
                "max": 0.999,
                "levels": (0.85, 0.90, 0.95),
                "description": "Minimum OOF predicted class probability required to relabel a TRAIN row.",
            }
        }

    def apply(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None = None,
        finding: Finding | None = None,
        target_group: str | None = None,
        parameters: dict[str, Any] | None = None,
        split_parquet_overrides: dict[SplitName, Path] | None = None,
        app_settings: AppSettings | None = None,
        work_dir: Path | None = None,
        seed: int | None = None,
        n_jobs: int | None = None,
        memory_limit_mb: int | None = None,
        timeout_sec: float | None = None,
    ) -> RepairResult:
        effective_params = dict(parameters) if parameters else {}
        if app_settings is not None and "conf_threshold" not in effective_params:
            effective_params["conf_threshold"] = float(app_settings.repair_relabel_conf_threshold)
        return super().apply(
            adapter,
            manifest,
            settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            parameters=effective_params,
            split_parquet_overrides=split_parquet_overrides,
            app_settings=app_settings,
            work_dir=work_dir,
            seed=seed,
            n_jobs=n_jobs,
            memory_limit_mb=memory_limit_mb,
            timeout_sec=timeout_sec,
        )

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None,
        finding: Finding | None,
        target_group: str | None,
        parameters: dict[str, Any],
        split_parquet_overrides: dict[SplitName, Path] | None,
        app_settings: AppSettings | None,
        work_dir: Path | None,
        seed: int | None,
        n_jobs: int | None,
        memory_limit_mb: int | None,
    ) -> RepairResult:
        t0 = time.perf_counter()
        (
            resolved_seed,
            resolved_n_jobs,
            train_df,
            val_df,
            feature_cols,
            row_ids,
            ranking,
            _,
            va_binned,
            resolved_group,
            used_sampling,
        ) = _prepare_noise_context(
            adapter=adapter,
            manifest=manifest,
            settings=settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            split_parquet_overrides=split_parquet_overrides,
            app_settings=app_settings,
            seed=seed,
            n_jobs=n_jobs,
            memory_limit_mb=memory_limit_mb,
        )

        conf_thr = float(parameters["conf_threshold"])
        n_train = len(train_df)
        disagree = ranking.pred_idx != ranking.y_idx
        high_conf = disagree & (ranking.p_pred >= conf_thr)
        candidate_pos = np.flatnonzero(high_conf)
        if len(candidate_pos) > 0:
            order = np.lexsort((row_ids[candidate_pos], -ranking.p_pred[candidate_pos]))
            candidate_pos = candidate_pos[order]

        y_new = train_df[settings.target_column].to_numpy().copy()
        y_idx_mut = ranking.y_idx.copy()
        class_counts = np.bincount(y_idx_mut).astype(np.int64)
        relabelled_ids: list[int] = []

        for pos in candidate_pos.tolist():
            old_cls = int(y_idx_mut[pos])
            new_cls = int(ranking.pred_idx[pos])
            if class_counts[old_cls] <= 1:
                continue
            y_new[pos] = ranking.pred_labels[pos]
            class_counts[old_cls] -= 1
            class_counts[new_cls] += 1
            relabelled_ids.append(int(row_ids[pos]))

        cleaned_df = train_df.copy()
        cleaned_df[settings.target_column] = y_new
        out_dir = _resolve_repair_out_dir(manifest, app_settings, work_dir)
        cleaned_path = _write_cleaned_train_parquet(
            cleaned_df,
            out_dir=out_dir,
            tag=f"relabel_high_conf:{manifest.dataset_id}:{conf_thr}:{resolved_seed}",
        )

        unfitted = adapter.clone_unfitted()
        configure_cloned_adapter(unfitted, seed=resolved_seed, n_jobs=resolved_n_jobs)
        candidate = unfitted.fit(cleaned_df[feature_cols], y_new)

        target_metrics, overall_metrics, per_group = _evaluate_noise_repair_validation(
            baseline_adapter=adapter,
            candidate_adapter=candidate,
            val_df=val_df,
            feature_cols=feature_cols,
            settings=settings,
            val_binned=va_binned,
            target_group_key=resolved_group,
            app_settings=app_settings,
        )

        n_relabelled = len(relabelled_ids)
        frac_relabelled = n_relabelled / max(1, n_train)
        est_noise_rate = len(ranking.ranked_positions) / max(1, n_train)
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)

        recorded_params = {
            "conf_threshold": conf_thr,
            "target_group": resolved_group,
            "n_train_before": n_train,
            "n_train_after": n_train,
            "n_removed": 0,
            "fraction_removed": 0.0,
            "n_relabelled": n_relabelled,
            "fraction_relabelled": round(frac_relabelled, 6),
            "n_downweighted": 0,
            "fraction_downweighted": 0.0,
            "estimated_noise_rate": round(est_noise_rate, 6),
            "k_folds_used": ranking.k_folds_used,
            "cleaned_train_path": str(cleaned_path),
            "relabelled_row_ids": relabelled_ids,
            "used_sampling": used_sampling,
        }
        what_changed = (
            f"Relabelled {n_relabelled}/{n_train} ({frac_relabelled:.1%}) high-confidence OOF TRAIN disagreements "
            f"(conf_threshold={conf_thr:.2f}); saved cleaned TRAIN to '{cleaned_path.name}'; "
            f"VALIDATION overall accuracy delta {overall_metrics['delta_accuracy']:+.4f}."
        )
        return RepairResult(
            repair_name=self.name,
            candidate_adapter=candidate,
            target_val_metrics=target_metrics,
            overall_val_metrics=overall_metrics,
            per_group_val_metrics=per_group,
            time_cost_sec=elapsed,
            what_changed=what_changed,
            parameters=recorded_params,
            status=RepairStatus.OK,
            reason="",
        )


class DownweightNoiseRepair(BaseRepair):
    """Keep all TRAIN rows and assign low sample weights to OOF suspect rows.

    Recomputes the full uncapped OOF ranking on TRAIN and routes normalized `sample_weight`
    through `ModelAdapter.fit()` for sklearn Pipelines, XGBoost, LightGBM, and CatBoost.
    """

    @property
    def name(self) -> str:
        return "downweight_noise"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.NOISY_LABELS, FailureType.SUBGROUP_DROP)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "suspect_weight": {
                "default": 0.20,
                "type": float,
                "min": 0.0,
                "max": 0.9,
                "levels": (0.1, 0.2, 0.5),
                "description": "Relative sample weight assigned to OOF suspect rows (clean rows start at 1.0).",
            }
        }

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None,
        finding: Finding | None,
        target_group: str | None,
        parameters: dict[str, Any],
        split_parquet_overrides: dict[SplitName, Path] | None,
        app_settings: AppSettings | None,
        work_dir: Path | None,
        seed: int | None,
        n_jobs: int | None,
        memory_limit_mb: int | None,
    ) -> RepairResult:
        t0 = time.perf_counter()
        ok_sw, sw_reason = supports_sample_weight(adapter)
        if not ok_sw:
            raise ValueError(sw_reason)

        (
            resolved_seed,
            resolved_n_jobs,
            train_df,
            val_df,
            feature_cols,
            row_ids,
            ranking,
            _,
            va_binned,
            resolved_group,
            used_sampling,
        ) = _prepare_noise_context(
            adapter=adapter,
            manifest=manifest,
            settings=settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=target_group,
            split_parquet_overrides=split_parquet_overrides,
            app_settings=app_settings,
            seed=seed,
            n_jobs=n_jobs,
            memory_limit_mb=memory_limit_mb,
        )

        suspect_w = float(parameters["suspect_weight"])
        n_train = len(train_df)
        raw_weights = np.where(ranking.is_suspect, suspect_w, 1.0).astype(np.float64)
        mean_w = float(np.mean(raw_weights))
        if mean_w <= 0.0:
            raise ValueError("All TRAIN rows were downweighted to zero weight; cannot fit model.")
        weights = raw_weights / mean_w

        n_downweighted = int(np.sum(ranking.is_suspect))
        frac_downweighted = n_downweighted / max(1, n_train)
        est_noise_rate = n_downweighted / max(1, n_train)

        unfitted = adapter.clone_unfitted()
        configure_cloned_adapter(unfitted, seed=resolved_seed, n_jobs=resolved_n_jobs)
        candidate = unfitted.fit(
            train_df[feature_cols],
            train_df[settings.target_column].to_numpy(),
            sample_weight=weights,
        )

        target_metrics, overall_metrics, per_group = _evaluate_noise_repair_validation(
            baseline_adapter=adapter,
            candidate_adapter=candidate,
            val_df=val_df,
            feature_cols=feature_cols,
            settings=settings,
            val_binned=va_binned,
            target_group_key=resolved_group,
            app_settings=app_settings,
        )

        clean_mask = ~ranking.is_suspect
        norm_clean_w = float(weights[clean_mask][0]) if np.any(clean_mask) else 1.0
        norm_suspect_w = float(weights[ranking.is_suspect][0]) if n_downweighted > 0 else suspect_w
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)

        recorded_params = {
            "suspect_weight": suspect_w,
            "normalized_suspect_weight": round(norm_suspect_w, 6),
            "normalized_clean_weight": round(norm_clean_w, 6),
            "target_group": resolved_group,
            "n_train_before": n_train,
            "n_train_after": n_train,
            "n_removed": 0,
            "fraction_removed": 0.0,
            "n_relabelled": 0,
            "fraction_relabelled": 0.0,
            "n_downweighted": n_downweighted,
            "fraction_downweighted": round(frac_downweighted, 6),
            "estimated_noise_rate": round(est_noise_rate, 6),
            "k_folds_used": ranking.k_folds_used,
            "downweighted_row_ids": [int(row_ids[p]) for p in ranking.ranked_positions],
            "used_sampling": used_sampling,
        }
        what_changed = (
            f"Downweighted {n_downweighted}/{n_train} ({frac_downweighted:.1%}) OOF suspect TRAIN rows "
            f"(raw suspect_weight={suspect_w}, normalized={norm_suspect_w:.3f}); "
            f"VALIDATION overall accuracy delta {overall_metrics['delta_accuracy']:+.4f}."
        )
        return RepairResult(
            repair_name=self.name,
            candidate_adapter=candidate,
            target_val_metrics=target_metrics,
            overall_val_metrics=overall_metrics,
            per_group_val_metrics=per_group,
            time_cost_sec=elapsed,
            what_changed=what_changed,
            parameters=recorded_params,
            status=RepairStatus.OK,
            reason="",
        )


class ResampleSubgroupRepair(BaseRepair):
    """Drop or downweight OOF suspects inside a targeted subgroup, then rebalance that subgroup.

    Requires a subgroup target (`target_group`, a `SUBGROUP_DROP` Finding, or a matching Diagnosis
    entry). Recomputes uncapped OOF suspect ranking via `compute_oof_noise_ranking` on TRAIN clones.
    """

    @property
    def name(self) -> str:
        return "resample_subgroup"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.NOISY_LABELS, FailureType.SUBGROUP_DROP)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "action": {
                "default": "drop",
                "type": str,
                "choices": ("drop", "downweight"),
                "description": "Whether to drop or downweight OOF suspects inside the targeted subgroup.",
            },
            "balance_mode": {
                "default": "oversample",
                "type": str,
                "choices": ("oversample", "undersample"),
                "description": "How to rebalance the targeted subgroup after cleaning its suspects.",
            },
            "suspect_weight": {
                "default": 0.10,
                "type": float,
                "min": 0.0,
                "max": 0.9,
                "description": "Sample weight assigned to in-group suspects when action='downweight'.",
            },
            "max_group_drop_fraction": {
                "default": 0.60,
                "type": float,
                "min": 0.05,
                "max": 0.85,
                "description": "Maximum fraction of the targeted subgroup's TRAIN rows that can be dropped.",
            },
        }

    def _apply_impl(
        self,
        adapter: ModelAdapter,
        manifest: SplitManifest | PublicSplitManifest,
        settings: DatasetSettings,
        *,
        diagnosis: Diagnosis | None,
        finding: Finding | None,
        target_group: str | None,
        parameters: dict[str, Any],
        split_parquet_overrides: dict[SplitName, Path] | None,
        app_settings: AppSettings | None,
        work_dir: Path | None,
        seed: int | None,
        n_jobs: int | None,
        memory_limit_mb: int | None,
    ) -> RepairResult:
        t0 = time.perf_counter()
        action = str(parameters["action"])
        balance_mode = str(parameters["balance_mode"])
        suspect_w = float(parameters["suspect_weight"])
        max_grp_drop = float(parameters["max_group_drop_fraction"])

        if action == "downweight":
            ok_sw, sw_reason = supports_sample_weight(adapter)
            if not ok_sw:
                raise ValueError(sw_reason)

        resolved_group_hint = _extract_optional_subgroup_key(target_group, finding, diagnosis)
        if resolved_group_hint is None:
            raise ValueError(
                "ResampleSubgroupRepair requires a subgroup target (Finding, Diagnosis, or target_group)."
            )

        (
            resolved_seed,
            resolved_n_jobs,
            train_df,
            val_df,
            feature_cols,
            row_ids,
            ranking,
            tr_binned,
            va_binned,
            resolved_group,
            used_sampling,
        ) = _prepare_noise_context(
            adapter=adapter,
            manifest=manifest,
            settings=settings,
            diagnosis=diagnosis,
            finding=finding,
            target_group=resolved_group_hint,
            split_parquet_overrides=split_parquet_overrides,
            app_settings=app_settings,
            seed=seed,
            n_jobs=n_jobs,
            memory_limit_mb=memory_limit_mb,
        )
        assert resolved_group is not None

        train_mask = _group_mask_from_key(resolved_group, train_df, tr_binned)
        val_mask = _group_mask_from_key(resolved_group, val_df, va_binned)
        n_train = len(train_df)
        n_group_before = int(np.sum(train_mask))
        if n_group_before == 0 or n_group_before == n_train:
            raise ValueError(
                f"Target subgroup '{resolved_group}' has {n_group_before}/{n_train} TRAIN rows."
            )
        if not np.any(val_mask):
            raise ValueError(f"Target subgroup '{resolved_group}' has 0 VALIDATION rows.")

        in_group_suspects = np.asarray(
            [pos for pos in ranking.ranked_positions.tolist() if train_mask[pos]], dtype=np.int64
        )
        rng = np.random.default_rng(resolved_seed)

        n_removed = 0
        n_downweighted = 0
        removed_ids: list[int] = []
        downweighted_ids: list[int] = []
        sample_weights: np.ndarray | None = None

        if action == "drop":
            max_drop_count = max(0, min(len(in_group_suspects), round(max_grp_drop * n_group_before)))
            if n_group_before - max_drop_count < 5 and n_group_before >= 5:
                max_drop_count = max(0, n_group_before - 5)
            drop_pos = _select_class_safe_drop_positions(in_group_suspects, ranking.y_idx, max_drop_count)
            drop_set = set(drop_pos.tolist())
            n_removed = len(drop_pos)
            removed_ids = [int(row_ids[p]) for p in drop_pos]
            clean_target_pos = np.asarray(
                [p for p in np.flatnonzero(train_mask).tolist() if p not in drop_set],
                dtype=np.int64,
            )
        else:
            drop_set = set()
            clean_target_pos = np.flatnonzero(train_mask)
            n_downweighted = len(in_group_suspects)
            downweighted_ids = [int(row_ids[p]) for p in in_group_suspects]

        other_pos = np.flatnonzero(~train_mask)
        n_clean_target = len(clean_target_pos)
        n_other = len(other_pos)

        _, _, _, max_rows = resolve_runtime_budget(app_settings, resolved_seed, resolved_n_jobs, None)
        if balance_mode == "oversample":
            desired_g = max(n_clean_target, min(n_other, max(n_clean_target, max_rows - n_other)))
            extra = desired_g - n_clean_target
            if extra > 0 and n_clean_target > 0:
                extra_pos = rng.choice(clean_target_pos, size=extra, replace=True)
                final_pos = np.concatenate([clean_target_pos, extra_pos, other_pos])
            else:
                final_pos = np.concatenate([clean_target_pos, other_pos])
        else:
            desired_other = min(n_other, max(1, n_clean_target))
            chosen_other = (
                rng.choice(other_pos, size=desired_other, replace=False)
                if desired_other < n_other
                else other_pos
            )
            final_pos = np.concatenate([clean_target_pos, chosen_other])

        rng.shuffle(final_pos)
        final_df = train_df.iloc[final_pos].reset_index(drop=True)

        if action == "downweight":
            base_row_weights = np.ones(n_train, dtype=np.float64)
            base_row_weights[in_group_suspects] = suspect_w
            w_raw = base_row_weights[final_pos]
            mean_w = float(np.mean(w_raw))
            if mean_w <= 0.0:
                raise ValueError("Resampled weights sum to zero; cannot fit model.")
            sample_weights = w_raw / mean_w

        out_dir = _resolve_repair_out_dir(manifest, app_settings, work_dir)
        cleaned_path = _write_cleaned_train_parquet(
            final_df,
            out_dir=out_dir,
            tag=f"resample_subgroup:{manifest.dataset_id}:{resolved_group}:{action}:{balance_mode}:{resolved_seed}",
        )

        unfitted = adapter.clone_unfitted()
        configure_cloned_adapter(unfitted, seed=resolved_seed, n_jobs=resolved_n_jobs)
        candidate = unfitted.fit(
            final_df[feature_cols],
            final_df[settings.target_column].to_numpy(),
            sample_weight=sample_weights,
        )

        target_metrics, overall_metrics, per_group = _evaluate_noise_repair_validation(
            baseline_adapter=adapter,
            candidate_adapter=candidate,
            val_df=val_df,
            feature_cols=feature_cols,
            settings=settings,
            val_binned=va_binned,
            target_group_key=resolved_group,
            app_settings=app_settings,
        )

        est_noise_rate = len(ranking.ranked_positions) / max(1, n_train)
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        recorded_params = {
            "action": action,
            "balance_mode": balance_mode,
            "suspect_weight": suspect_w,
            "max_group_drop_fraction": max_grp_drop,
            "target_group": resolved_group,
            "n_train_before": n_train,
            "n_train_after": len(final_df),
            "n_group_before": n_group_before,
            "n_group_suspects": len(in_group_suspects),
            "n_removed": n_removed,
            "fraction_removed": round(n_removed / max(1, n_train), 6),
            "n_relabelled": 0,
            "fraction_relabelled": 0.0,
            "n_downweighted": n_downweighted,
            "fraction_downweighted": round(n_downweighted / max(1, n_train), 6),
            "estimated_noise_rate": round(est_noise_rate, 6),
            "k_folds_used": ranking.k_folds_used,
            "cleaned_train_path": str(cleaned_path),
            "removed_row_ids": removed_ids,
            "downweighted_row_ids": downweighted_ids,
            "used_sampling": used_sampling,
        }
        what_changed = (
            f"Cleaned subgroup '{resolved_group}' via action='{action}' ({n_removed} dropped, "
            f"{n_downweighted} downweighted) then '{balance_mode}' to {len(final_df)} TRAIN rows; "
            f"VALIDATION target delta {target_metrics['delta_accuracy']:+.4f}, "
            f"overall delta {overall_metrics['delta_accuracy']:+.4f}."
        )
        return RepairResult(
            repair_name=self.name,
            candidate_adapter=candidate,
            target_val_metrics=target_metrics,
            overall_val_metrics=overall_metrics,
            per_group_val_metrics=per_group,
            time_cost_sec=elapsed,
            what_changed=what_changed,
            parameters=recorded_params,
            status=RepairStatus.OK,
            reason="",
        )


register_repair(DropSuspectLabelsRepair())
register_repair(RelabelHighConfRepair())
register_repair(DownweightNoiseRepair())
register_repair(ResampleSubgroupRepair())
