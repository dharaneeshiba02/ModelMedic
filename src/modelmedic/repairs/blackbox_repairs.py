"""Black-box compatible threshold / class-multiplier post-processing repair (VALIDATION split-tuned)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedShuffleSplit

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.settings_loader import AppSettings
from modelmedic.repairs.base import (
    BaseRepair,
    compute_classification_metrics,
    load_repair_splits,
    resolve_feature_columns,
    resolve_runtime_budget,
)
from modelmedic.repairs.registry import register_repair
from modelmedic.repairs.subgroup_repairs import (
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


class ThresholdAdjustedAdapter(ModelAdapter):
    """BLACK_BOX wrapper applying calibrated class probability multipliers / decision thresholds.

    Never mutates the wrapped base adapter. With identity parameters (`multipliers` all equal
    or binary `threshold=0.5`), returns predictions and probabilities identical to the wrapped adapter.
    """

    def __init__(
        self,
        base_adapter: ModelAdapter,
        multipliers: Sequence[float] | None = None,
        threshold: float | None = None,
    ) -> None:
        wrapped_meta = base_adapter.metadata.model_copy(
            update={"adapter_level": AdapterLevel.BLACK_BOX}
        )
        super().__init__(wrapped_meta)
        self._base_adapter = base_adapter
        self._classes = np.asarray(base_adapter.classes_)
        n_classes = len(self._classes)

        if threshold is not None:
            if n_classes != 2:
                raise ValueError(
                    f"Binary decision threshold requires 2 classes, got {n_classes}."
                )
            if not (0.0 < threshold < 1.0):
                raise ValueError(f"threshold must be in (0, 1), got {threshold}.")
            self._multipliers = np.array([float(threshold), 1.0 - float(threshold)], dtype=np.float64)
            self._threshold: float | None = float(threshold)
        elif multipliers is not None:
            arr = np.asarray(multipliers, dtype=np.float64)
            if arr.shape != (n_classes,):
                raise ValueError(
                    f"multipliers length {len(arr)} must match n_classes={n_classes}."
                )
            if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
                raise ValueError("All probability multipliers must be positive finite numbers.")
            self._multipliers = arr.copy()
            self._threshold = None
        else:
            self._multipliers = np.ones(n_classes, dtype=np.float64)
            self._threshold = 0.5 if n_classes == 2 else None

        # Exact short-circuit when all multipliers are equal so identity wrapper is bit-identical.
        self._is_identity = np.allclose(self._multipliers, self._multipliers[0], atol=1e-12)

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return self._base_adapter.n_features

    @property
    def multipliers(self) -> np.ndarray:
        """Copy of positive class multipliers applied to base `predict_proba`."""
        return self._multipliers.copy()

    @property
    def decision_threshold(self) -> float | None:
        """Binary positive-class threshold if binary mode was used."""
        return self._threshold

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        raw = self._base_adapter.predict_proba(X)
        if self._is_identity:
            return raw
        scaled = raw * self._multipliers[None, :]
        return self._normalize_proba(scaled, len(raw))

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        if self._is_identity:
            return self._base_adapter.predict(X)
        proba = self.predict_proba(X)
        return self._classes[np.argmax(proba, axis=1)]


def _stratified_val_halves(
    y_val: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y_val)
    if n < 4:
        raise ValueError(f"VALIDATION split requires at least 4 rows for half-split tuning, got {n}.")
    _, counts = np.unique(y_val, return_counts=True)
    if np.min(counts) >= 2:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        tune_idx, eval_idx = next(splitter.split(np.zeros(n), y_val))
        return np.sort(tune_idx), np.sort(eval_idx)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    half = n // 2
    return np.sort(perm[:half]), np.sort(perm[half:])


def _score_rule(
    y_true: np.ndarray,
    pred_idx: np.ndarray,
    classes: np.ndarray,
    target_mask: np.ndarray | None,
) -> float:
    preds = classes[pred_idx]
    overall = float(np.mean(y_true == preds))
    if target_mask is not None and int(np.sum(target_mask)) >= 5:
        tg_acc = float(np.mean(y_true[target_mask] == preds[target_mask]))
        return 0.5 * tg_acc + 0.5 * overall
    return overall


class ThresholdPostProcessRepair(BaseRepair):
    """Tune binary decision threshold or multiclass probability multipliers on a VALIDATION half."""

    @property
    def name(self) -> str:
        return "threshold_postprocess"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.DATA_SHIFT, FailureType.SUBGROUP_DROP)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.BLACK_BOX

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "mode": {
                "default": "auto",
                "type": str,
                "choices": ("auto", "identity", "binary_threshold", "multiclass_multipliers"),
                "description": "Threshold rule mode ('auto' chooses binary vs multiclass from model).",
            },
            "min_tune_gain": {
                "default": 0.002,
                "type": float,
                "min": 0.0,
                "max": 0.25,
                "description": "Minimum tuning-half objective gain required to depart from identity.",
            },
            "max_multiplier": {
                "default": 2.5,
                "type": float,
                "min": 1.0,
                "max": 5.0,
                "description": "Upper bound on per-class probability multipliers in multiclass search.",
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
        resolved_seed, _, _, max_rows = resolve_runtime_budget(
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
        if val_df.empty:
            raise ValueError("VALIDATION split must be non-empty.")

        feature_cols = resolve_feature_columns(list(val_df.columns), adapter, settings)
        X_val = val_df[feature_cols]
        y_val = val_df[settings.target_column].to_numpy()
        classes = adapter.classes_
        n_classes = len(classes)

        min_val_rows_cfg = app_settings.repair_threshold_min_val_rows if app_settings else 0
        min_val_rows = min_val_rows_cfg if min_val_rows_cfg > 0 else 50 * n_classes
        if len(val_df) < min_val_rows:
            return RepairResult(
                repair_name=self.name,
                candidate_adapter=None,
                time_cost_sec=round(time.perf_counter() - t0, 6),
                status=RepairStatus.SKIPPED,
                reason=(
                    f"Insufficient validation rows for threshold tuning: "
                    f"got {len(val_df)}, require at least {min_val_rows} "
                    f"(n_classes={n_classes})."
                ),
                parameters_used={
                    "mode": str(parameters["mode"]),
                    "min_val_rows": min_val_rows,
                    "val_rows": len(val_df),
                },
            )

        mode = str(parameters["mode"])
        min_tune_gain = float(parameters["min_tune_gain"])
        max_mult = float(parameters["max_multiplier"])

        if mode == "binary_threshold" and n_classes != 2:
            raise ValueError(f"mode='binary_threshold' requires 2 classes, got {n_classes}.")

        resolved_group: str | None = None
        if target_group and target_group.strip():
            resolved_group = target_group.strip()
        elif finding is not None and finding.failure_type == FailureType.SUBGROUP_DROP and finding.affected_group:
            resolved_group = finding.affected_group
        elif diagnosis is not None:
            for item in diagnosis.findings:
                if item.failure_type == FailureType.SUBGROUP_DROP and item.affected_group:
                    resolved_group = item.affected_group
                    break

        n_bins = app_settings.detector_subgroup_n_bins if app_settings else 4
        max_groups = app_settings.detector_max_groups if app_settings else 20
        _, va_binned = _prepare_binned_sensitive_maps(
            train_df if not train_df.empty else val_df,
            val_df,
            settings.sensitive_columns,
            n_bins=n_bins,
        )
        val_target_mask_all = (
            _group_mask_from_key(resolved_group, val_df, va_binned)
            if resolved_group is not None
            else None
        )

        tune_idx, eval_idx = _stratified_val_halves(y_val, seed=resolved_seed)
        raw_proba_all = adapter.predict_proba(X_val)
        proba_tune = raw_proba_all[tune_idx]
        y_tune = y_val[tune_idx]
        tg_mask_tune = val_target_mask_all[tune_idx] if val_target_mask_all is not None else None

        base_pred_tune_idx = np.argmax(proba_tune, axis=1)
        base_tune_score = _score_rule(y_tune, base_pred_tune_idx, classes, tg_mask_tune)

        chosen_threshold: float | None = None
        chosen_multipliers = np.ones(n_classes, dtype=np.float64)

        if mode == "identity":
            chosen_threshold = 0.5 if n_classes == 2 else None
        elif mode == "binary_threshold" or (mode == "auto" and n_classes == 2):
            best_thr = 0.5
            best_score = base_tune_score
            # Grid centered around 0.50; depart from 0.50 only if gain exceeds min_tune_gain.
            thr_grid = np.linspace(0.20, 0.80, 25)
            for thr_val in thr_grid:
                thr = float(round(thr_val, 4))
                if abs(thr - 0.5) < 1e-9:
                    continue
                pred_idx = (proba_tune[:, 1] >= thr).astype(np.int64)
                score = _score_rule(y_tune, pred_idx, classes, tg_mask_tune)
                if score > best_score + 1e-12 and (score - base_tune_score) >= min_tune_gain:
                    best_score = score
                    best_thr = thr
                elif abs(score - best_score) <= 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5):
                    best_thr = thr
            chosen_threshold = best_thr
            chosen_multipliers = np.array([best_thr, 1.0 - best_thr], dtype=np.float64)
        else:
            mults = np.ones(n_classes, dtype=np.float64)
            best_score = base_tune_score
            min_mult = 1.0 / max_mult
            grid = sorted(
                {round(float(x), 4) for x in np.geomspace(min_mult, max_mult, 9)} | {1.0}
            )
            for _ in range(2):
                for cls_idx in range(n_classes):
                    cur_best_m = mults[cls_idx]
                    for cand_m in grid:
                        trial = mults.copy()
                        trial[cls_idx] = cand_m
                        pred_idx = np.argmax(proba_tune * trial[None, :], axis=1)
                        score = _score_rule(y_tune, pred_idx, classes, tg_mask_tune)
                        if score > best_score + 1e-12 and (score - base_tune_score) >= min_tune_gain:
                            best_score = score
                            cur_best_m = cand_m
                    mults[cls_idx] = cur_best_m
            chosen_multipliers = mults

        wrapper = ThresholdAdjustedAdapter(
            base_adapter=adapter,
            multipliers=None if chosen_threshold is not None else chosen_multipliers.tolist(),
            threshold=chosen_threshold,
        )

        # Evaluate baseline vs wrapper separately on BOTH halves; final candidate score uses held-out eval half.
        y_eval = y_val[eval_idx]
        X_val_tune = X_val.iloc[tune_idx]
        X_val_eval = X_val.iloc[eval_idx]

        base_tune_pred = classes[np.argmax(raw_proba_all[tune_idx], axis=1)]
        cand_tune_pred = wrapper.predict(X_val_tune)
        base_tune_acc = float(np.mean(y_tune == base_tune_pred))
        cand_tune_acc = float(np.mean(y_tune == cand_tune_pred))

        base_eval_pred = classes[np.argmax(raw_proba_all[eval_idx], axis=1)]
        cand_eval_pred = wrapper.predict(X_val_eval)
        labels = list(classes)

        b_ev_acc, b_ev_f1, b_ev_rec = compute_classification_metrics(y_eval, base_eval_pred, labels)
        c_ev_acc, c_ev_f1, c_ev_rec = compute_classification_metrics(y_eval, cand_eval_pred, labels)

        tg_mask_eval = val_target_mask_all[eval_idx] if val_target_mask_all is not None else None
        if tg_mask_eval is not None and np.any(tg_mask_eval):
            other_mask_eval = ~tg_mask_eval
            b_other = float(np.mean(y_eval[other_mask_eval] == base_eval_pred[other_mask_eval])) if np.any(other_mask_eval) else b_ev_acc
            c_other = float(np.mean(y_eval[other_mask_eval] == cand_eval_pred[other_mask_eval])) if np.any(other_mask_eval) else c_ev_acc
            b_tg_acc, b_tg_f1, b_tg_rec = compute_classification_metrics(y_eval[tg_mask_eval], base_eval_pred[tg_mask_eval], labels)
            c_tg_acc, c_tg_f1, c_tg_rec = compute_classification_metrics(y_eval[tg_mask_eval], cand_eval_pred[tg_mask_eval], labels)
            target_metrics = {
                "accuracy": round(c_tg_acc, 6),
                "macro_f1": round(c_tg_f1, 6),
                "macro_recall": round(c_tg_rec, 6),
                "baseline_accuracy": round(b_tg_acc, 6),
                "baseline_macro_f1": round(b_tg_f1, 6),
                "baseline_macro_recall": round(b_tg_rec, 6),
                "delta_accuracy": round(c_tg_acc - b_tg_acc, 6),
                "delta_macro_f1": round(c_tg_f1 - b_tg_f1, 6),
                "delta_macro_recall": round(c_tg_rec - b_tg_rec, 6),
                "val_size": float(int(np.sum(tg_mask_eval))),
            }
        else:
            b_other = b_ev_acc
            c_other = c_ev_acc
            target_metrics = {
                "accuracy": round(c_ev_acc, 6),
                "macro_f1": round(c_ev_f1, 6),
                "macro_recall": round(c_ev_rec, 6),
                "baseline_accuracy": round(b_ev_acc, 6),
                "baseline_macro_f1": round(b_ev_f1, 6),
                "baseline_macro_recall": round(b_ev_rec, 6),
                "delta_accuracy": round(c_ev_acc - b_ev_acc, 6),
                "delta_macro_f1": round(c_ev_f1 - b_ev_f1, 6),
                "delta_macro_recall": round(c_ev_rec - b_ev_rec, 6),
                "val_size": float(len(y_eval)),
            }

        overall_metrics: dict[str, float] = {
            "accuracy": round(c_ev_acc, 6),
            "macro_f1": round(c_ev_f1, 6),
            "macro_recall": round(c_ev_rec, 6),
            "baseline_accuracy": round(b_ev_acc, 6),
            "baseline_macro_f1": round(b_ev_f1, 6),
            "baseline_macro_recall": round(b_ev_rec, 6),
            "delta_accuracy": round(c_ev_acc - b_ev_acc, 6),
            "delta_macro_f1": round(c_ev_f1 - b_ev_f1, 6),
            "delta_macro_recall": round(c_ev_rec - b_ev_rec, 6),
            "other_groups_accuracy": round(c_other, 6),
            "baseline_other_groups_accuracy": round(b_other, 6),
            "delta_other_groups_accuracy": round(c_other - b_other, 6),
            "tune_half_baseline_accuracy": round(base_tune_acc, 6),
            "tune_half_candidate_accuracy": round(cand_tune_acc, 6),
            "tune_half_delta_accuracy": round(cand_tune_acc - base_tune_acc, 6),
            "eval_half_baseline_accuracy": round(b_ev_acc, 6),
            "eval_half_candidate_accuracy": round(c_ev_acc, 6),
            "eval_half_delta_accuracy": round(c_ev_acc - b_ev_acc, 6),
            "n_val_tune_rows": float(len(y_tune)),
            "n_val_eval_rows": float(len(y_eval)),
            "n_val_rows": float(len(y_eval)),
        }

        per_group: dict[str, dict[str, float]] = {}
        grp_rows: list[tuple[float, str, np.ndarray]] = []
        for col in settings.sensitive_columns:
            arr_eval = va_binned[col][eval_idx]
            valid = ~pd.isna(arr_eval)
            for val in sorted(set(arr_eval[valid].tolist()), key=str):
                g_mask = valid & (arr_eval == val)
                if np.any(g_mask):
                    g_b = float(np.mean(y_eval[g_mask] == base_eval_pred[g_mask]))
                    grp_rows.append((g_b, f"{col}={val}", g_mask))
        grp_rows.sort(key=lambda item: (item[0], item[1]))
        for _, key, g_mask in grp_rows[:max_groups]:
            gb_acc, gb_f1, gb_rec = compute_classification_metrics(y_eval[g_mask], base_eval_pred[g_mask], labels)
            gc_acc, gc_f1, gc_rec = compute_classification_metrics(y_eval[g_mask], cand_eval_pred[g_mask], labels)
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

        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        recorded_params: dict[str, Any] = {
            "mode": mode,
            "min_tune_gain": min_tune_gain,
            "max_multiplier": max_mult,
            "target_group": resolved_group,
            "threshold": chosen_threshold,
            "multipliers": [round(float(x), 6) for x in wrapper.multipliers],
            "is_identity": wrapper._is_identity,
            "n_val_tune_rows": len(y_tune),
            "n_val_eval_rows": len(y_eval),
            "used_sampling": used_sampling,
        }
        what_changed = (
            f"Tuned post-processing decision rule on stratified half of VALIDATION "
            f"({len(y_tune)} tune / {len(y_eval)} held-out rows; "
            f"threshold={chosen_threshold}, multipliers={recorded_params['multipliers']}); "
            f"tune half delta {overall_metrics['tune_half_delta_accuracy']:+.4f}, "
            f"held-out eval half delta {overall_metrics['eval_half_delta_accuracy']:+.4f}."
        )
        return RepairResult(
            repair_name=self.name,
            candidate_adapter=wrapper,
            target_val_metrics=target_metrics,
            overall_val_metrics=overall_metrics,
            per_group_val_metrics=per_group,
            time_cost_sec=elapsed,
            what_changed=what_changed,
            parameters=recorded_params,
            status=RepairStatus.OK,
            reason="",
        )


register_repair(ThresholdPostProcessRepair())
