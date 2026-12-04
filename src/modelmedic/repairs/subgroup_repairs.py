"""Subgroup-drop repairs: sample reweighting and row-ID group balancing (TRAIN/VAL only)."""

from __future__ import annotations

import hashlib
import inspect
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.pipeline import Pipeline

from modelmedic.adapters.base import ModelAdapter
from modelmedic.data.io import ROW_ID_COL
from modelmedic.data.settings_loader import AppSettings
from modelmedic.repairs.base import (
    BaseRepair,
    compute_classification_metrics,
    configure_cloned_adapter,
    load_repair_splits,
    resolve_feature_columns,
    resolve_runtime_budget,
)
from modelmedic.repairs.registry import register_repair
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

_BIN_VAL_RE = re.compile(r"^q\d+\[([^,]+),([^\]]+)\]$")


def _supports_sample_weight(adapter: ModelAdapter) -> tuple[bool, str]:
    """Verify whether the underlying model accepts `sample_weight` in `.fit()`."""
    raw_model = getattr(adapter, "_model", None)
    if raw_model is None:
        return True, ""

    target_est = raw_model.steps[-1][1] if isinstance(raw_model, Pipeline) else raw_model
    try:
        sig_params = inspect.signature(target_est.fit).parameters
    except (TypeError, ValueError):
        return True, ""

    accepts = "sample_weight" in sig_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    )
    if not accepts:
        return (
            False,
            f"Final estimator '{type(target_est).__name__}' does not accept `sample_weight` in fit().",
        )
    return True, ""


def _assign_quantile_bins(
    arr: np.ndarray,
    interior_edges: np.ndarray,
    labels: list[str],
) -> np.ndarray:
    out = np.empty(len(arr), dtype=object)
    out[:] = None
    valid = ~pd.isna(arr)
    if np.any(valid):
        nums = arr[valid].astype(np.float64)
        bin_ids = np.searchsorted(interior_edges, nums, side="right")
        out[valid] = np.array([labels[int(b)] for b in bin_ids], dtype=object)
    return out


def _prepare_binned_sensitive_maps(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    sensitive_columns: Sequence[str],
    n_bins: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Bin numeric sensitive columns using TRAIN quantiles; keep categoricals intact."""
    tr_map: dict[str, np.ndarray] = {}
    va_map: dict[str, np.ndarray] = {}

    for col in sensitive_columns:
        tr_arr = train_df[col].to_numpy()
        va_arr = val_df[col].to_numpy()
        is_num = (
            len(tr_arr) > 0
            and np.issubdtype(tr_arr.dtype, np.number)
            and not np.issubdtype(tr_arr.dtype, np.bool_)
        )
        if not is_num:
            tr_map[col] = tr_arr
            va_map[col] = va_arr
            continue

        clean = tr_arr[~pd.isna(tr_arr)].astype(np.float64)
        if len(np.unique(clean)) <= n_bins:
            tr_map[col] = tr_arr
            va_map[col] = va_arr
            continue

        edges = np.unique(np.quantile(clean, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            tr_map[col] = tr_arr
            va_map[col] = va_arr
            continue

        labels = [f"q{i + 1}[{edges[i]:.4g},{edges[i + 1]:.4g}]" for i in range(len(edges) - 1)]
        interior = edges[1:-1]
        tr_map[col] = _assign_quantile_bins(tr_arr, interior, labels)
        va_map[col] = _assign_quantile_bins(va_arr, interior, labels)

    return tr_map, va_map


def _clause_mask(
    raw_series: pd.Series,
    binned_arr: np.ndarray,
    expected_val_str: str,
) -> np.ndarray:
    """Match a single `col=val` clause against binned strings, raw values, or interval bounds."""
    valid_binned = ~pd.isna(binned_arr)
    binned_str = np.array([str(v) if ok else "" for v, ok in zip(binned_arr, valid_binned, strict=True)])
    mask = valid_binned & (binned_str == expected_val_str)
    if np.any(mask):
        return mask

    raw_arr = raw_series.to_numpy()
    valid_raw = ~pd.isna(raw_arr)
    raw_str = np.array([str(v) if ok else "" for v, ok in zip(raw_arr, valid_raw, strict=True)])
    mask = valid_raw & (raw_str == expected_val_str)
    if np.any(mask):
        return mask

    bin_match = _BIN_VAL_RE.match(expected_val_str.strip())
    if bin_match and np.issubdtype(raw_arr.dtype, np.number):
        lo = float(bin_match.group(1))
        hi = float(bin_match.group(2))
        nums = np.where(valid_raw, raw_arr.astype(np.float64), np.nan)
        tol = 1e-9 + 1e-6 * max(abs(lo), abs(hi))
        return valid_raw & (nums >= (lo - tol)) & (nums <= (hi + tol))

    return np.zeros(len(raw_arr), dtype=bool)


def _group_mask_from_key(
    group_key: str,
    df: pd.DataFrame,
    binned_map: dict[str, np.ndarray],
) -> np.ndarray:
    clauses = [part.strip() for part in group_key.split(" & ") if part.strip()]
    if not clauses:
        raise ValueError("Target subgroup key must not be empty.")

    mask = np.ones(len(df), dtype=bool)
    for clause in clauses:
        if "=" not in clause:
            raise ValueError(f"Invalid subgroup clause '{clause}' in '{group_key}'; expected 'col=val'.")
        col, val_str = clause.split("=", 1)
        col = col.strip()
        val_str = val_str.strip()
        if col not in df.columns:
            raise ValueError(f"Sensitive column '{col}' from '{group_key}' not present in data.")
        binned = binned_map.get(col, df[col].to_numpy())
        mask &= _clause_mask(df[col], binned, val_str)
    return mask


def _resolve_target_subgroup(
    *,
    target_group: str | None,
    finding: Finding | None,
    diagnosis: Diagnosis | None,
    settings: DatasetSettings,
    val_df: pd.DataFrame,
    val_binned: dict[str, np.ndarray],
    val_correct: np.ndarray,
    min_group_size: int,
) -> str:
    if target_group and target_group.strip():
        return target_group.strip()
    if finding is not None and finding.failure_type == FailureType.SUBGROUP_DROP and finding.affected_group:
        return finding.affected_group
    if diagnosis is not None:
        for item in diagnosis.findings:
            if item.failure_type == FailureType.SUBGROUP_DROP and item.affected_group:
                return item.affected_group

    if not settings.sensitive_columns:
        raise ValueError("Cannot infer target subgroup: `settings.sensitive_columns` is empty.")

    # Honest fallback when running without an upstream Finding (e.g., clean data):
    # select the lowest-accuracy VALIDATION group meeting minimum size (or any non-empty group).
    eligible: list[tuple[float, int, str]] = []
    fallback: list[tuple[float, int, str]] = []
    for col in settings.sensitive_columns:
        arr = val_binned[col]
        valid = ~pd.isna(arr)
        for val in sorted(set(arr[valid].tolist()), key=str):
            mask = valid & (arr == val)
            cnt = int(np.sum(mask))
            if cnt == 0 or cnt == len(val_df):
                continue
            acc = float(np.mean(val_correct[mask]))
            key = f"{col}={val}"
            fallback.append((acc, -cnt, key))
            if cnt >= min_group_size:
                eligible.append((acc, -cnt, key))

    pool = eligible if eligible else fallback
    if not pool:
        raise ValueError("No valid non-trivial subgroup found in `settings.sensitive_columns`.")
    pool.sort()
    return pool[0][2]


def _evaluate_validation_comparison(
    *,
    baseline_adapter: ModelAdapter,
    candidate_adapter: ModelAdapter,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    target_group_key: str,
    val_target_mask: np.ndarray,
    val_binned: dict[str, np.ndarray],
    sensitive_columns: Sequence[str],
    max_groups: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    """Compute baseline vs candidate VALIDATION metrics (target group, overall, per-group)."""
    X_val = val_df[list(feature_cols)]
    y_val = val_df[target_col].to_numpy()
    labels = list(baseline_adapter.classes_)

    base_proba = baseline_adapter.predict_proba(X_val)
    cand_proba = candidate_adapter.predict_proba(X_val)
    base_pred = baseline_adapter.classes_[np.argmax(base_proba, axis=1)]
    cand_pred = candidate_adapter.classes_[np.argmax(cand_proba, axis=1)]

    base_ov_acc, base_ov_f1, base_ov_rec = compute_classification_metrics(y_val, base_pred, labels)
    cand_ov_acc, cand_ov_f1, cand_ov_rec = compute_classification_metrics(y_val, cand_pred, labels)

    other_mask = ~val_target_mask
    if np.any(other_mask):
        base_other_acc = float(np.mean(y_val[other_mask] == base_pred[other_mask]))
        cand_other_acc = float(np.mean(y_val[other_mask] == cand_pred[other_mask]))
    else:
        base_other_acc = base_ov_acc
        cand_other_acc = cand_ov_acc

    base_tg_acc, base_tg_f1, base_tg_rec = compute_classification_metrics(
        y_val[val_target_mask], base_pred[val_target_mask], labels
    )
    cand_tg_acc, cand_tg_f1, cand_tg_rec = compute_classification_metrics(
        y_val[val_target_mask], cand_pred[val_target_mask], labels
    )

    target_metrics: dict[str, float] = {
        "accuracy": round(cand_tg_acc, 6),
        "macro_f1": round(cand_tg_f1, 6),
        "macro_recall": round(cand_tg_rec, 6),
        "baseline_accuracy": round(base_tg_acc, 6),
        "baseline_macro_f1": round(base_tg_f1, 6),
        "baseline_macro_recall": round(base_tg_rec, 6),
        "delta_accuracy": round(cand_tg_acc - base_tg_acc, 6),
        "delta_macro_f1": round(cand_tg_f1 - base_tg_f1, 6),
        "delta_macro_recall": round(cand_tg_rec - base_tg_rec, 6),
        "val_size": float(int(np.sum(val_target_mask))),
    }

    overall_metrics: dict[str, float] = {
        "accuracy": round(cand_ov_acc, 6),
        "macro_f1": round(cand_ov_f1, 6),
        "macro_recall": round(cand_ov_rec, 6),
        "baseline_accuracy": round(base_ov_acc, 6),
        "baseline_macro_f1": round(base_ov_f1, 6),
        "baseline_macro_recall": round(base_ov_rec, 6),
        "delta_accuracy": round(cand_ov_acc - base_ov_acc, 6),
        "delta_macro_f1": round(cand_ov_f1 - base_ov_f1, 6),
        "delta_macro_recall": round(cand_ov_rec - base_ov_rec, 6),
        "other_groups_accuracy": round(cand_other_acc, 6),
        "baseline_other_groups_accuracy": round(base_other_acc, 6),
        "delta_other_groups_accuracy": round(cand_other_acc - base_other_acc, 6),
        "n_val_rows": float(len(y_val)),
    }

    # Build per-group comparison across sensitive columns (always retaining target_group_key).
    candidates: list[tuple[float, str, np.ndarray]] = []
    seen_keys: set[str] = set()
    for col in sensitive_columns:
        arr = val_binned[col]
        valid = ~pd.isna(arr)
        for val in sorted(set(arr[valid].tolist()), key=str):
            key = f"{col}={val}"
            g_mask = valid & (arr == val)
            if not np.any(g_mask):
                continue
            g_base_acc = float(np.mean(y_val[g_mask] == base_pred[g_mask]))
            candidates.append((g_base_acc, key, g_mask))
            seen_keys.add(key)

    candidates.sort(key=lambda item: (item[0], item[1]))
    kept = candidates[:max_groups]
    if target_group_key not in {k for _, k, _ in kept}:
        kept = [(base_tg_acc, target_group_key, val_target_mask), *kept[: max(0, max_groups - 1)]]

    per_group: dict[str, dict[str, float]] = {}
    for _, key, g_mask in kept:
        b_acc, b_f1, b_rec = compute_classification_metrics(y_val[g_mask], base_pred[g_mask], labels)
        c_acc, c_f1, c_rec = compute_classification_metrics(y_val[g_mask], cand_pred[g_mask], labels)
        per_group[key] = {
            "accuracy": round(c_acc, 6),
            "macro_f1": round(c_f1, 6),
            "macro_recall": round(c_rec, 6),
            "baseline_accuracy": round(b_acc, 6),
            "baseline_macro_f1": round(b_f1, 6),
            "baseline_macro_recall": round(b_rec, 6),
            "delta_accuracy": round(c_acc - b_acc, 6),
            "val_size": float(int(np.sum(g_mask))),
        }

    return target_metrics, overall_metrics, per_group


def _prepare_subgroup_context(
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
    int,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    str,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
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
    n_bins = app_settings.detector_subgroup_n_bins if app_settings else 4
    min_group_size = app_settings.detector_min_group_size if app_settings else 30

    tr_binned, va_binned = _prepare_binned_sensitive_maps(
        train_df, val_df, settings.sensitive_columns, n_bins=n_bins
    )

    base_val_proba = adapter.predict_proba(val_df[feature_cols])
    base_val_pred = adapter.classes_[np.argmax(base_val_proba, axis=1)]
    val_correct = (val_df[settings.target_column].to_numpy() == base_val_pred).astype(np.float64)

    resolved_group = _resolve_target_subgroup(
        target_group=target_group,
        finding=finding,
        diagnosis=diagnosis,
        settings=settings,
        val_df=val_df,
        val_binned=va_binned,
        val_correct=val_correct,
        min_group_size=min_group_size,
    )

    train_mask = _group_mask_from_key(resolved_group, train_df, tr_binned)
    val_mask = _group_mask_from_key(resolved_group, val_df, va_binned)
    if not np.any(train_mask) or np.all(train_mask):
        raise ValueError(
            f"Target subgroup '{resolved_group}' has {int(np.sum(train_mask))}/{len(train_df)} "
            "TRAIN rows; cannot contrast target group against other rows."
        )
    if not np.any(val_mask):
        raise ValueError(f"Target subgroup '{resolved_group}' has 0 VALIDATION rows.")

    return (
        resolved_seed,
        resolved_n_jobs,
        max_rows,
        train_df,
        val_df,
        feature_cols,
        resolved_group,
        train_mask,
        val_mask,
        va_binned,
        used_sampling,
    )


class SubgroupReweightRepair(BaseRepair):
    """Refit a cloned model with inverse group frequency sample weights scaled by a multiplier."""

    @property
    def name(self) -> str:
        return "subgroup_reweight"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "multiplier": {
                "default": 2.0,
                "type": float,
                "min": 1.0,
                "max": 20.0,
                "levels": (1.5, 2.0, 4.0),
                "description": "Multiplier applied to inverse group frequency weight for the weak group.",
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
        ok_sw, sw_reason = _supports_sample_weight(adapter)
        if not ok_sw:
            raise ValueError(sw_reason)

        (
            resolved_seed,
            resolved_n_jobs,
            _,
            train_df,
            val_df,
            feature_cols,
            resolved_group,
            train_mask,
            val_mask,
            va_binned,
            used_sampling,
        ) = _prepare_subgroup_context(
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

        multiplier = float(parameters["multiplier"])
        n_total = len(train_df)
        n_g = int(np.sum(train_mask))
        n_rest = n_total - n_g

        raw_w_g = (n_total / (2.0 * n_g)) * multiplier
        raw_w_rest = n_total / (2.0 * n_rest)
        weights = np.where(train_mask, raw_w_g, raw_w_rest).astype(np.float64)
        weights /= float(np.mean(weights))

        target_weight = float(weights[train_mask][0])
        other_weight = float(weights[~train_mask][0])
        weight_ratio = target_weight / max(other_weight, 1e-12)

        unfitted = adapter.clone_unfitted()
        configure_cloned_adapter(unfitted, seed=resolved_seed, n_jobs=resolved_n_jobs)
        candidate = unfitted.fit(
            train_df[feature_cols],
            train_df[settings.target_column].to_numpy(),
            sample_weight=weights,
        )

        max_groups = app_settings.detector_max_groups if app_settings else 20
        target_metrics, overall_metrics, per_group = _evaluate_validation_comparison(
            baseline_adapter=adapter,
            candidate_adapter=candidate,
            val_df=val_df,
            feature_cols=feature_cols,
            target_col=settings.target_column,
            target_group_key=resolved_group,
            val_target_mask=val_mask,
            val_binned=va_binned,
            sensitive_columns=settings.sensitive_columns,
            max_groups=max_groups,
        )

        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        recorded_params = {
            "multiplier": multiplier,
            "target_group": resolved_group,
            "target_weight": round(target_weight, 6),
            "other_weight": round(other_weight, 6),
            "weight_ratio": round(weight_ratio, 6),
            "n_train_target": n_g,
            "n_train_other": n_rest,
            "used_sampling": used_sampling,
        }
        delta_tg = target_metrics["delta_accuracy"]
        delta_ov = overall_metrics["delta_accuracy"]
        what_changed = (
            f"Refitted cloned '{adapter.family}' model with inverse-frequency sample weights "
            f"(multiplier={multiplier}, target_group='{resolved_group}', "
            f"target_weight={target_weight:.3f}, other_weight={other_weight:.3f}); "
            f"VALIDATION target accuracy delta {delta_tg:+.4f}, overall delta {delta_ov:+.4f}."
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


class GroupBalanceRepair(BaseRepair):
    """Balance TRAIN by oversampling weak subgroup or undersampling others via a new row-ID file."""

    @property
    def name(self) -> str:
        return "group_balance"

    @property
    def targets(self) -> tuple[FailureType, ...]:
        return (FailureType.SUBGROUP_DROP,)

    @property
    def required_level(self) -> AdapterLevel:
        return AdapterLevel.REFITTABLE

    @property
    def parameters(self) -> dict[str, dict[str, Any]]:
        return {
            "mode": {
                "default": "oversample",
                "type": str,
                "choices": ("oversample", "undersample"),
                "description": "Resample TRAIN by oversampling the weak group or undersampling other groups.",
            },
            "target_ratio": {
                "default": 1.0,
                "type": float,
                "min": 0.25,
                "max": 4.0,
                "description": "Desired ratio of target subgroup rows to non-target rows in TRAIN.",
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
        (
            resolved_seed,
            resolved_n_jobs,
            max_rows,
            train_df,
            val_df,
            feature_cols,
            resolved_group,
            train_mask,
            val_mask,
            va_binned,
            used_sampling,
        ) = _prepare_subgroup_context(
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

        mode = str(parameters["mode"])
        target_ratio = float(parameters["target_ratio"])
        rng = np.random.default_rng(resolved_seed)

        target_pos = np.flatnonzero(train_mask)
        other_pos = np.flatnonzero(~train_mask)
        n_g = len(target_pos)
        n_rest = len(other_pos)

        if mode == "oversample":
            desired_g = max(n_g, round(n_rest * target_ratio))
            max_g_budget = max(n_g, max_rows - n_rest)
            desired_g = min(desired_g, max_g_budget)
            extra = desired_g - n_g
            if extra > 0:
                extra_pos = rng.choice(target_pos, size=extra, replace=True)
                balanced_pos = np.concatenate([target_pos, extra_pos, other_pos])
            else:
                balanced_pos = np.concatenate([target_pos, other_pos])
        else:
            desired_rest = min(n_rest, max(1, round(n_g / target_ratio)))
            chosen_other = (
                rng.choice(other_pos, size=desired_rest, replace=False)
                if desired_rest < n_rest
                else other_pos
            )
            balanced_pos = np.concatenate([target_pos, chosen_other])

        rng.shuffle(balanced_pos)

        if ROW_ID_COL in train_df.columns:
            balanced_row_ids = train_df.iloc[balanced_pos][ROW_ID_COL].to_numpy(dtype=np.uint32)
        else:
            balanced_row_ids = balanced_pos.astype(np.uint32)

        out_root = (
            work_dir
            if work_dir is not None
            else (
                (app_settings.data_dir / "repairs")
                if app_settings is not None
                else (Path(manifest.parquet_path).parent / "repairs")
            )
        )
        out_root.mkdir(parents=True, exist_ok=True)
        key_digest = hashlib.sha1(
            f"{manifest.dataset_id}:{resolved_group}:{mode}:{target_ratio}:{resolved_seed}".encode()
        ).hexdigest()[:10]
        row_ids_path = out_root / f"group_balance_{mode}_s{resolved_seed}_{key_digest}.parquet"
        pl.DataFrame({ROW_ID_COL: pl.Series(balanced_row_ids.tolist(), dtype=pl.UInt32)}).write_parquet(
            row_ids_path
        )

        balanced_df = train_df.iloc[balanced_pos].reset_index(drop=True)
        unfitted = adapter.clone_unfitted()
        configure_cloned_adapter(unfitted, seed=resolved_seed, n_jobs=resolved_n_jobs)
        candidate = unfitted.fit(
            balanced_df[feature_cols],
            balanced_df[settings.target_column].to_numpy(),
        )

        max_groups = app_settings.detector_max_groups if app_settings else 20
        target_metrics, overall_metrics, per_group = _evaluate_validation_comparison(
            baseline_adapter=adapter,
            candidate_adapter=candidate,
            val_df=val_df,
            feature_cols=feature_cols,
            target_col=settings.target_column,
            target_group_key=resolved_group,
            val_target_mask=val_mask,
            val_binned=va_binned,
            sensitive_columns=settings.sensitive_columns,
            max_groups=max_groups,
        )

        n_g_after = int(np.sum(train_mask[balanced_pos]))
        n_rest_after = len(balanced_pos) - n_g_after
        elapsed = round(max(0.0, time.perf_counter() - t0), 6)
        recorded_params = {
            "mode": mode,
            "target_ratio": target_ratio,
            "target_group": resolved_group,
            "row_ids_path": str(row_ids_path),
            "n_train_before": len(train_df),
            "n_train_after": len(balanced_pos),
            "n_train_target_before": n_g,
            "n_train_target_after": n_g_after,
            "n_train_other_after": n_rest_after,
            "used_sampling": used_sampling,
        }
        delta_tg = target_metrics["delta_accuracy"]
        delta_ov = overall_metrics["delta_accuracy"]
        what_changed = (
            f"Balanced TRAIN ({mode}, target_ratio={target_ratio}, target_group='{resolved_group}') "
            f"from ({n_g} target, {n_rest} other) to ({n_g_after} target, {n_rest_after} other) rows; "
            f"saved row IDs to '{row_ids_path.name}' and refitted '{adapter.family}' clone; "
            f"VALIDATION target accuracy delta {delta_tg:+.4f}, overall delta {delta_ov:+.4f}."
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


register_repair(SubgroupReweightRepair())
register_repair(GroupBalanceRepair())
