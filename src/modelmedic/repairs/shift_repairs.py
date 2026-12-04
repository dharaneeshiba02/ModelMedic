"""Covariate/data-shift repairs operating strictly on TRAIN and VALIDATION features.

Isolation guarantees:
    `compute_importance_weights` accepts ONLY feature DataFrames (`X_train`, `X_val`)
    and never accepts target labels from TRAIN or VALIDATION. Held-out evaluation splits
    are never loaded or referenced, and original adapters and data files are never
    modified in place.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.settings_loader import AppSettings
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
from modelmedic.repairs.subgroup_repairs import _prepare_binned_sensitive_maps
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


def _build_domain_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    num_cols = X_df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def compute_importance_weights(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    *,
    clip_max: float = 10.0,
    seed: int = 42,
    n_jobs: int = 1,
) -> tuple[np.ndarray, dict[str, float]]:
    """Estimate TRAIN importance weights `p(validation|x) / p(train|x)` from FEATURES ONLY.

    Never accepts labels from TRAIN or VALIDATION so target outcomes cannot leak into
    density-ratio weights. Returns normalized weights (mean 1.0) and diagnostic metrics.
    """
    if X_train.empty or X_val.empty:
        raise ValueError("X_train and X_val must both be non-empty to estimate importance weights.")
    if clip_max < 1.0:
        raise ValueError(f"clip_max must be >= 1.0, got {clip_max}.")

    cols = list(X_train.columns)
    X_tr = X_train[cols]
    X_va = X_val[cols]
    X_all = pd.concat([X_tr, X_va], axis=0, ignore_index=True)

    n_tr = len(X_tr)
    n_va = len(X_va)
    domain_y = np.concatenate([np.zeros(n_tr, dtype=np.int64), np.ones(n_va, dtype=np.int64)])

    n_splits = min(5, n_tr, n_va)
    if n_splits < 2:
        weights = np.ones(n_tr, dtype=np.float64)
        return weights, {
            "effective_sample_size": float(n_tr),
            "ess_fraction": 1.0,
            "fraction_clipped": 0.0,
            "domain_auc": 0.5,
            "overlap_fraction": 1.0,
        }

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_p_val = np.empty(len(domain_y), dtype=np.float64)

    for fold_idx, (tr_idx, oof_idx) in enumerate(splitter.split(X_all, domain_y)):
        clf = Pipeline(
            [
                ("pre", _build_domain_preprocessor(X_all)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=40,
                        max_depth=5,
                        min_samples_leaf=8,
                        random_state=seed + fold_idx,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
        clf.fit(X_all.iloc[tr_idx], domain_y[tr_idx])
        proba = clf.predict_proba(X_all.iloc[oof_idx])
        classes = list(clf.classes_)
        val_col = classes.index(1) if 1 in classes else -1
        oof_p_val[oof_idx] = proba[:, val_col]

    domain_auc = float(roc_auc_score(domain_y, oof_p_val))
    p_val_tr = np.clip(oof_p_val[:n_tr], 1e-4, 1.0 - 1e-4)
    p_tr_tr = 1.0 - p_val_tr

    # Adjust odds by prior ratio n_tr / n_va so density ratio equals 1.0 when splits match.
    raw_ratio = (p_val_tr / p_tr_tr) * (float(n_tr) / float(n_va))
    overlap_fraction = float(np.mean(raw_ratio >= 0.05))

    clipped_mask = (raw_ratio > clip_max) | (raw_ratio < 1e-4)
    fraction_clipped = float(np.mean(clipped_mask))

    w_clipped = np.clip(raw_ratio, 1e-4, clip_max)
    mean_w = float(np.mean(w_clipped))
    weights = w_clipped / (mean_w if mean_w > 0.0 else 1.0)

    ess = float((np.sum(weights) ** 2) / max(float(np.sum(weights ** 2)), 1e-12))
    ess_fraction = float(ess / max(1, n_tr))

    diagnostics = {
        "effective_sample_size": round(ess, 4),
        "ess_fraction": round(ess_fraction, 6),
        "fraction_clipped": round(fraction_clipped, 6),
        "domain_auc": round(domain_auc, 6),
        "overlap_fraction": round(overlap_fraction, 6),
    }
    return weights, diagnostics


class ImportanceReweightRepair(BaseRepair):
    """Refit a cloned model on TRAIN using feature-only covariate shift importance weights."""

    @property
    def name(self) -> str:
        return "importance_reweight"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.DATA_SHIFT,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "clip_max": {
                "default": 10.0,
                "type": float,
                "min": 1.0,
                "max": 100.0,
                "levels": (5.0, 10.0, 20.0),
                "description": "Upper clip bound for raw density-ratio importance weights.",
            },
            "min_ess_fraction": {
                "default": 0.10,
                "type": float,
                "min": 0.01,
                "max": 0.90,
                "description": "Minimum effective sample size fraction of TRAIN required to refit.",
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
        if app_settings is not None and "min_ess_fraction" not in effective_params:
            effective_params["min_ess_fraction"] = float(app_settings.repair_min_ess_fraction)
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
        ok_sw, sw_reason = supports_sample_weight(adapter)
        if not ok_sw:
            raise ValueError(sw_reason)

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
        clip_max = float(parameters["clip_max"])
        min_ess_frac = float(parameters["min_ess_fraction"])
        if app_settings is not None:
            min_ess_frac = max(min_ess_frac, float(app_settings.repair_min_ess_fraction))

        weights, weight_diag = compute_importance_weights(
            train_df[feature_cols],
            val_df[feature_cols],
            clip_max=clip_max,
            seed=resolved_seed,
            n_jobs=resolved_n_jobs,
        )

        ess_frac = weight_diag["ess_fraction"]
        overlap_frac = weight_diag["overlap_fraction"]
        domain_auc = weight_diag["domain_auc"]
        no_overlap = ess_frac < min_ess_frac or (domain_auc >= 0.995 and overlap_frac < min_ess_frac)

        recorded_params: dict[str, Any] = {
            "clip_max": clip_max,
            "min_ess_fraction": min_ess_frac,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "used_sampling": used_sampling,
            **weight_diag,
        }

        if no_overlap:
            elapsed = round(max(0.0, time.perf_counter() - t0), 6)
            return RepairResult(
                repair_name=self.name,
                candidate_adapter=None,
                time_cost_sec=elapsed,
                what_changed="",
                parameters=recorded_params,
                status=RepairStatus.SKIPPED,
                reason=(
                    f"No sufficient overlap between TRAIN and VALIDATION "
                    f"(ess_fraction={ess_frac:.1%}, overlap={overlap_frac:.1%}, "
                    f"min_ess_fraction={min_ess_frac:.1%}, domain_auc={domain_auc:.3f})."
                ),
            )

        unfitted = adapter.clone_unfitted()
        configure_cloned_adapter(unfitted, seed=resolved_seed, n_jobs=resolved_n_jobs)
        candidate = unfitted.fit(
            train_df[feature_cols],
            train_df[settings.target_column].to_numpy(),
            sample_weight=weights,
        )

        # Evaluate baseline and candidate on VALIDATION (overall, targeted, per-group).
        X_val = val_df[feature_cols]
        y_val = val_df[settings.target_column].to_numpy()
        labels = list(adapter.classes_)
        base_pred = adapter.classes_[np.argmax(adapter.predict_proba(X_val), axis=1)]
        cand_pred = candidate.classes_[np.argmax(candidate.predict_proba(X_val), axis=1)]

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

        n_bins = app_settings.detector_subgroup_n_bins if app_settings else 4
        max_groups = app_settings.detector_max_groups if app_settings else 20
        _, va_binned = _prepare_binned_sensitive_maps(
            train_df, val_df, settings.sensitive_columns, n_bins=n_bins
        )
        per_group: dict[str, dict[str, float]] = {}
        grp_rows: list[tuple[float, str, np.ndarray]] = []
        for col in settings.sensitive_columns:
            arr = va_binned[col]
            valid = ~pd.isna(arr)
            for val in sorted(set(arr[valid].tolist()), key=str):
                g_mask = valid & (arr == val)
                if np.any(g_mask):
                    g_b = float(np.mean(y_val[g_mask] == base_pred[g_mask]))
                    grp_rows.append((g_b, f"{col}={val}", g_mask))
        grp_rows.sort(key=lambda item: (item[0], item[1]))
        for _, key, g_mask in grp_rows[:max_groups]:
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

        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        what_changed = (
            f"Refitted cloned '{adapter.family}' model with feature-only covariate shift importance weights "
            f"(clip_max={clip_max}, ESS={weight_diag['effective_sample_size']:.1f} [{ess_frac:.1%}], "
            f"clipped={weight_diag['fraction_clipped']:.1%}, domain_auc={domain_auc:.3f}); "
            f"VALIDATION accuracy delta {overall_metrics['delta_accuracy']:+.4f}."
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


register_repair(ImportanceReweightRepair())
