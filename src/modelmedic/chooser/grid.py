"""Cached offline scenario x action outcome grid builder for Smart Chooser evaluation.

Why isolation rules apply here:
    Calls `verify_repair` once per `(scenario_id, action_id)` cell via `VaultAccess` to record
    ground-truth final accept/reject outcomes for offline evaluation. Never reads VAULT rows
    directly, and stores validation-derived metrics separately from `vault_*` outcome columns
    so chooser training/replay never accesses `vault_*` columns.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.chooser.context import build_context_vector
from modelmedic.chooser.interface import (
    STOP_ACTION_ID,
    ActionSpec,
    build_action_catalog,
    filter_available_actions,
)
from modelmedic.chooser.reward import compute_reward, compute_validation_harm_elsewhere
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import VaultAccess, create_four_way_split, to_public_manifest
from modelmedic.detectors.noise_detector import inspect_noisy_labels
from modelmedic.detectors.shift_detector import detect_data_shift
from modelmedic.detectors.subgroup_detector import detect_subgroup_drop
from modelmedic.injectors.data_shift import inject_data_shift, inject_data_shift_tilt
from modelmedic.injectors.noisy_labels import inject_noisy_labels, inject_noisy_labels_asymmetric
from modelmedic.injectors.subgroup_drop import (
    inject_subgroup_drop,
    inject_subgroup_underrepresented,
)
from modelmedic.repairs.base import (
    compute_classification_metrics,
    load_repair_splits,
    resolve_feature_columns,
)
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry
from modelmedic.repairs.runner import RepairRunState, execute_repair
from modelmedic.repairs.subgroup_repairs import _prepare_binned_sensitive_maps
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    Diagnosis,
    Finding,
    ModelMetadata,
    RepairResult,
    RepairStatus,
    SplitManifest,
    SplitName,
    TaskType,
)
from modelmedic.verifier.evaluator import verify_repair

GRID_SCHEMA_VERSION = "1.0"

_GRID_DATASETS: tuple[str, ...] = (
    "synth_binary_subpop",
    "synth_multiclass_subpop",
    "synth_credit_tabular",
)
_GRID_FAMILIES: tuple[str, ...] = (
    "logreg",
    "random_forest",
    "hist_gbm",
    "xgboost",
    "lightgbm",
)


def _scenario_specs(grid_size: Literal["small", "medium", "full"]) -> list[tuple[str, float]]:
    if grid_size == "small":
        return [
            ("clean", 0.0),
            ("subgroup_underrepresented", 0.75),
            ("noisy_labels_uniform", 0.25),
            ("data_shift_tilt", 0.60),
        ]
    if grid_size == "medium":
        return [
            ("clean", 0.0),
            ("subgroup_underrepresented", 0.75),
            ("subgroup_flip", 0.20),
            ("subgroup_flip", 0.35),
            ("noisy_labels_uniform", 0.10),
            ("noisy_labels_uniform", 0.20),
            ("noisy_labels_uniform", 0.30),
            ("noisy_labels_asymmetric", 0.25),
            ("data_shift_mean_scale", 0.50),
            ("data_shift_tilt", 0.65),
        ]
    return [
        ("clean", 0.0),
        ("subgroup_underrepresented", 0.50),
        ("subgroup_underrepresented", 0.75),
        ("subgroup_underrepresented", 0.90),
        ("subgroup_flip", 0.20),
        ("subgroup_flip", 0.35),
        ("noisy_labels_uniform", 0.10),
        ("noisy_labels_uniform", 0.20),
        ("noisy_labels_uniform", 0.30),
        ("noisy_labels_asymmetric", 0.15),
        ("noisy_labels_asymmetric", 0.25),
        ("noisy_labels_asymmetric", 0.35),
        ("data_shift_mean_scale", 0.25),
        ("data_shift_mean_scale", 0.50),
        ("data_shift_mean_scale", 0.75),
        ("data_shift_tilt", 0.35),
        ("data_shift_tilt", 0.65),
        ("data_shift_tilt", 0.85),
    ]


def _make_grid_dataset(
    dataset_name: str,
    seed: int,
    root_dir: Path,
    *,
    target_rows: int = 20_000,
    fast_mode: bool = False,
    ratios: tuple[float, float, float, float] | None = None,
) -> tuple[SplitManifest, DatasetSettings]:
    if fast_mode:
        ds_rows = 250
    elif dataset_name == "synth_credit_tabular":
        ds_rows = 1400
    elif dataset_name == "synth_credit_tabular_10k":
        ds_rows = max(10_000, target_rows)
    else:
        ds_rows = max(200, target_rows)
    ds_dir = root_dir / f"{dataset_name}_s{seed}_n{ds_rows}"
    manifest_dir = ds_dir / "splits"
    pq_path = ds_dir / f"{dataset_name}.parquet"
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
        positive_label=1,
    )
    if (manifest_dir / "split_manifest.json").exists() and pq_path.exists():
        raw_manifest = json.loads((manifest_dir / "split_manifest.json").read_text(encoding="utf-8"))
        return SplitManifest.model_validate(raw_manifest), settings

    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if dataset_name == "synth_binary_subpop":
        n_rows = ds_rows
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        logit = np.where(group == "A", x0 + 0.9 * x1 + 0.25 * x2, -1.1 * x0 + 0.9 * x1 + 0.25 * x2)
        y = (logit > 0.0).astype(int)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "synth_multiclass_subpop":
        n_rows = ds_rows
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        score = np.where(group == "A", x0 + 0.9 * x1 + 0.2 * x2, -1.1 * x0 + 0.9 * x1 + 0.2 * x2)
        y = np.where(score < -0.5, 0, np.where(score > 0.5, 2, 1))
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    else:  # synth_credit_tabular (kept at natural 1,400 size unless fast_mode)
        n_rows = ds_rows
        income = rng.normal(0.0, 1.0, size=n_rows)
        debt = rng.normal(0.0, 1.0, size=n_rows)
        util = rng.normal(0.0, 1.0, size=n_rows)
        tenure = rng.normal(0.0, 1.0, size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        logit = (
            1.1 * income
            - 0.95 * debt
            - 0.5 * util
            + 0.35 * tenure
            + np.where(group == "B", -0.8 * income + 0.6 * debt, 0.0)
        )
        y = (logit > 0.0).astype(int)
        df = pl.DataFrame(
            {
                "income": income,
                "debt": debt,
                "util": util,
                "tenure": tenure,
                "group": group,
                "target": y,
            }
        )

    csv_path = ds_dir / f"{dataset_name}.csv"
    df.write_csv(csv_path)
    pq_path_out, _ = ingest_to_parquet(csv_path, ds_dir, settings)
    manifest = (
        create_four_way_split(pq_path_out, settings, manifest_dir, ratios=ratios, seed=seed)
        if ratios is not None
        else create_four_way_split(pq_path_out, settings, manifest_dir, seed=seed)
    )
    return manifest, settings


def _build_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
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


def _fit_family_adapter(
    family: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    seed: int,
    n_jobs: int,
    fast_mode: bool = False,
) -> ModelAdapter:
    pre = _build_preprocessor(X_train)
    n_classes = len(np.unique(y_train))

    if family == "logreg":
        est: Any = LogisticRegression(max_iter=1000, random_state=seed)
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        meta = ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=list(X_train.columns),
        )
        return SklearnAdapter(pipe, metadata=meta)

    if family == "random_forest":
        n_est = 10 if fast_mode else 30
        est = RandomForestClassifier(n_estimators=n_est, max_depth=8, random_state=seed, n_jobs=n_jobs)
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        meta = ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=list(X_train.columns),
        )
        return SklearnAdapter(pipe, metadata=meta)

    if family == "hist_gbm":
        max_it = 15 if fast_mode else 35
        est = HistGradientBoostingClassifier(max_iter=max_it, max_depth=4, random_state=seed)
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        meta = ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=list(X_train.columns),
        )
        return SklearnAdapter(pipe, metadata=meta)

    if family == "xgboost":
        est = XGBClassifier(
            n_estimators=30,
            max_depth=4,
            learning_rate=0.1,
            random_state=seed,
            n_jobs=n_jobs,
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
        )
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        meta = ModelMetadata(
            model_family="xgboost",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=list(X_train.columns),
        )
        return SklearnAdapter(pipe, metadata=meta)

    if family == "lightgbm":
        est = LGBMClassifier(
            n_estimators=30,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        meta = ModelMetadata(
            model_family="lightgbm",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=list(X_train.columns),
        )
        return SklearnAdapter(pipe, metadata=meta)

    raise ValueError(f"Unsupported grid model family: {family!r}")


def _split_validation_halves(
    y_val: np.ndarray,
    val_df: pd.DataFrame,
    sensitive_cols: Sequence[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split VALIDATION into stratified Half A (materialization) and Half B (reward)."""
    n = len(y_val)
    if n < 4:
        half = np.ones(n, dtype=bool)
        return half, half

    strata = pd.Series(y_val.astype(str))
    if sensitive_cols and sensitive_cols[0] in val_df.columns:
        candidate = strata + "_" + val_df[sensitive_cols[0]].astype(str).reset_index(drop=True)
        counts = candidate.value_counts()
        if int(counts.min()) >= 2:
            strata = candidate

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    try:
        idx_a, idx_b = next(splitter.split(np.zeros(n), strata))
    except ValueError:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        mid = n // 2
        idx_a, idx_b = perm[:mid], perm[mid:]

    mask_a = np.zeros(n, dtype=bool)
    mask_b = np.zeros(n, dtype=bool)
    mask_a[idx_a] = True
    mask_b[idx_b] = True
    return mask_a, mask_b


def _compute_slice_metrics(
    *,
    y_true: np.ndarray,
    base_pred: np.ndarray,
    cand_pred: np.ndarray,
    labels: list[object],
    val_binned: dict[str, np.ndarray],
    target_group: str | None,
    slice_mask: np.ndarray,
    min_group_size: int,
) -> dict[str, Any]:
    """Compute targeted, overall, and per-group metrics on a VALIDATION mask."""
    y_s = y_true[slice_mask]
    b_s = base_pred[slice_mask]
    c_s = cand_pred[slice_mask]

    b_ov_acc, b_ov_f1, b_ov_rec = compute_classification_metrics(y_s, b_s, labels)
    c_ov_acc, c_ov_f1, c_ov_rec = compute_classification_metrics(y_s, c_s, labels)

    overall = {
        "accuracy": round(c_ov_acc, 6),
        "macro_f1": round(c_ov_f1, 6),
        "macro_recall": round(c_ov_rec, 6),
        "baseline_accuracy": round(b_ov_acc, 6),
        "delta_accuracy": round(c_ov_acc - b_ov_acc, 6),
    }

    per_group: dict[str, dict[str, float]] = {}
    worst_other_drop = 0.0
    t_mask = np.zeros(len(y_true), dtype=bool)
    has_target = False

    for col, arr in val_binned.items():
        valid = (~pd.isna(arr)) & slice_mask
        for val in sorted(set(arr[valid].tolist()), key=str):
            g_key = f"{col}={val}"
            g_mask = valid & (arr == val)
            g_size = int(np.sum(g_mask))
            if g_size == 0:
                continue
            gb_acc, _, _ = compute_classification_metrics(y_true[g_mask], base_pred[g_mask], labels)
            gc_acc, _, _ = compute_classification_metrics(y_true[g_mask], cand_pred[g_mask], labels)
            delta = gc_acc - gb_acc
            per_group[g_key] = {
                "accuracy": round(gc_acc, 6),
                "baseline_accuracy": round(gb_acc, 6),
                "delta_accuracy": round(delta, 6),
                "val_size": float(g_size),
            }
            if target_group is not None and g_key == target_group:
                t_mask = g_mask
                has_target = True
            elif g_size >= min_group_size:
                worst_other_drop = max(worst_other_drop, gb_acc - gc_acc)

    if has_target:
        bt_acc, bt_f1, bt_rec = compute_classification_metrics(
            y_true[t_mask], base_pred[t_mask], labels
        )
        ct_acc, ct_f1, ct_rec = compute_classification_metrics(
            y_true[t_mask], cand_pred[t_mask], labels
        )
        targeted = {
            "accuracy": round(ct_acc, 6),
            "macro_f1": round(ct_f1, 6),
            "macro_recall": round(ct_rec, 6),
            "baseline_accuracy": round(bt_acc, 6),
            "delta_accuracy": round(ct_acc - bt_acc, 6),
        }
    else:
        targeted = dict(overall)

    harm_elsewhere = compute_validation_harm_elsewhere(
        overall_val_metrics=overall,
        per_group_val_metrics=per_group,
        target_group=target_group,
        min_group_size=min_group_size,
    )
    return {
        "targeted": targeted,
        "overall": overall,
        "per_group": per_group,
        "worst_other_drop": round(float(worst_other_drop), 6),
        "harm_elsewhere": harm_elsewhere,
    }


def _check_materialized_half_a(
    *,
    failure_mode: str,
    y_val: np.ndarray,
    base_pred: np.ndarray,
    half_a_mask: np.ndarray,
    val_binned: dict[str, np.ndarray],
    target_group: str | None,
    clean_ref_adapter: ModelAdapter | None,
    clean_val_df: pd.DataFrame,
    shifted_val_df: pd.DataFrame,
    feature_cols: list[str],
    gap_threshold: float,
    min_group_size: int,
) -> tuple[bool, float]:
    """Evaluate failure materialization strictly on Half A of VALIDATION."""
    if failure_mode == "clean":
        return False, 0.0

    y_a = y_val[half_a_mask]
    pred_a = base_pred[half_a_mask]
    acc_a = float(np.mean(y_a == pred_a)) if len(y_a) > 0 else 0.0

    if failure_mode.startswith("subgroup"):
        best_gap = 0.0
        for col, arr in val_binned.items():
            valid = (~pd.isna(arr)) & half_a_mask
            for val in sorted(set(arr[valid].tolist()), key=str):
                g_key = f"{col}={val}"
                if target_group is not None and g_key != target_group:
                    continue
                g_mask = valid & (arr == val)
                if int(np.sum(g_mask)) < max(5, min_group_size // 3):
                    continue
                g_acc = float(np.mean(y_val[g_mask] == base_pred[g_mask]))
                best_gap = max(best_gap, acc_a - g_acc)
        return best_gap >= gap_threshold, round(best_gap, 6)

    if failure_mode.startswith("noisy_labels"):
        if clean_ref_adapter is None:
            return False, 0.0
        clean_pred_a = clean_ref_adapter.classes_[
            np.argmax(clean_ref_adapter.predict_proba(shifted_val_df.iloc[half_a_mask][feature_cols]), axis=1)
        ]
        clean_acc_a = float(np.mean(y_a == clean_pred_a))
        drop = clean_acc_a - acc_a
        return drop >= 0.03, round(drop, 6)

    if failure_mode.startswith("data_shift"):
        if clean_ref_adapter is None:
            return False, 0.0
        target_col = next((c for c in clean_val_df.columns if c in {"target", "y"}), "target")
        y_clean = clean_val_df[target_col].to_numpy()
        unshift_pred = clean_ref_adapter.classes_[
            np.argmax(clean_ref_adapter.predict_proba(clean_val_df[feature_cols]), axis=1)
        ]
        unshift_acc = float(np.mean(y_clean == unshift_pred))
        drop = unshift_acc - acc_a
        return drop >= 0.03, round(drop, 6)

    return False, 0.0


def _atomic_write_parquet(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    df = pl.DataFrame(rows).sort(["scenario_id", "action_id"])
    fd, tmp_name = tempfile.mkstemp(prefix="grid_", suffix=".parquet", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _load_existing_grid_rows(out_path: Path, journal_path: Path) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        try:
            for row in pl.read_parquet(out_path).to_dicts():
                by_key[(str(row["scenario_id"]), str(row["action_id"]))] = row
        except Exception:
            pass
    if journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            try:
                row = json.loads(line_s)
                by_key[(str(row["scenario_id"]), str(row["action_id"]))] = row
            except json.JSONDecodeError:
                continue
    return list(by_key.values())


def build_outcome_grid(
    *,
    out_parquet_path: Path | None = None,
    work_dir: Path | None = None,
    app_settings: AppSettings | None = None,
    grid_size: Literal["small", "medium", "full"] | None = None,
    n_rows: int | None = None,
    scenario_slice: tuple[int, int] | None = None,
    drop_families_for_large: Sequence[str] = (),
    seed: int = 42,
    n_jobs: int | None = None,
    registry: RepairRegistry = DEFAULT_REGISTRY,
    verbose: bool = True,
) -> pl.DataFrame:
    """Build or resume a cached `(scenario_id, action_id)` outcome grid Parquet under `data/`.

    Stores full/half-A/half-B VALIDATION metrics, half-B reward, Verifier outcomes (`vault_*`),
    materialization flags, detector findings, and injector ground truth.
    """
    settings = app_settings or AppSettings(
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
    )
    resolved_size = grid_size or settings.chooser_grid_size
    resolved_rows = n_rows if n_rows is not None else settings.chooser_grid_rows
    resolved_n_jobs = min(2, n_jobs if n_jobs is not None else settings.n_jobs)
    resolved_out = out_parquet_path or settings.data_dir / f"chooser_grid_{resolved_size}.parquet"
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_work = work_dir or settings.data_dir / f".grid_work_{resolved_size}"
    resolved_work.mkdir(parents=True, exist_ok=True)
    journal_path = resolved_out.with_suffix(".jsonl")

    catalog = build_action_catalog(registry)
    scenarios_specs = _scenario_specs(resolved_size)
    if resolved_size == "small":
        datasets = ("synth_binary_subpop", "synth_credit_tabular")
        families = ("logreg", "hist_gbm")
        seeds = (seed,)
    elif resolved_size == "medium":
        datasets = _GRID_DATASETS
        families = _GRID_FAMILIES
        seeds = (seed,)
    else:
        datasets = _GRID_DATASETS
        families = _GRID_FAMILIES
        seeds = (seed, seed + 59)

    scenario_plan: list[tuple[str, str, str, float, int]] = []
    drop_set = set(drop_families_for_large)
    for ds_name in datasets:
        for fam in families:
            if resolved_rows >= 10_000 and ds_name != "synth_credit_tabular" and fam in drop_set:
                continue
            for mode_name, sev in scenarios_specs:
                if resolved_size == "small" and ds_name == "synth_credit_tabular" and (
                    fam == "hist_gbm" or mode_name == "subgroup_underrepresented"
                ):
                    continue
                for sc_seed in seeds:
                    sc_id = f"{ds_name}__{fam}__{mode_name}__{sev:.2f}__s{sc_seed}"
                    scenario_plan.append((sc_id, ds_name, fam, sev, sc_seed))

    if scenario_slice is not None:
        s_start, s_end = scenario_slice
        scenario_plan = scenario_plan[max(0, s_start) : min(len(scenario_plan), s_end)]

    existing_rows = _load_existing_grid_rows(resolved_out, journal_path)
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["scenario_id"]), str(r["action_id"])): r for r in existing_rows
    }

    total_scenarios = len(scenario_plan)
    if verbose:
        per_sc_est = 1.0 if resolved_size == "small" else (8.0 if resolved_rows >= 10_000 else 3.0)
        est_sec = max(1.0, total_scenarios * per_sc_est)
        print(
            f"[grid] size={resolved_size} rows={resolved_rows} scenarios={total_scenarios} "
            f"(already cached cells={len(rows_by_key)}) est_total~{est_sec:.0f}s"
        )

    t_start = time.perf_counter()
    completed_new_scenarios = 0
    clean_model_cache: dict[tuple[str, str, int], ModelAdapter] = {}

    for idx, (sc_id, ds_name, fam, sev, sc_seed) in enumerate(scenario_plan, start=1):
        # Fast-skip if STOP + at least 1 action already recorded or if all repair actions for this scenario exist?
        # Check if scenario already has a STOP row AND check if any cell is missing after finding discovery only if incomplete.
        # Even simpler: if STOP exists and scenario was marked finished in a sidecar or has all expected keys, skip;
        # otherwise evaluate scenario quickly and skip any cached `(sc_id, action_id)` cell!
        existing_for_sc = {aid for (sid, aid) in rows_by_key if sid == sc_id}
        if existing_for_sc and STOP_ACTION_ID in existing_for_sc and f"{sc_id}:__DONE__" in rows_by_key:
            continue

        # Check completion marker via journal/parquet: if scenario has STOP and all non-stop actions for its mode?
        # We run detectors/splits only when STOP_ACTION_ID is missing OR we need to verify remaining actions.
        manifest, ds_settings = _make_grid_dataset(
            ds_name,
            sc_seed,
            resolved_work / "datasets",
            target_rows=resolved_rows,
            fast_mode=(resolved_size == "small"),
            ratios=settings.split_ratios,
        )
        overrides: dict[SplitName, Path] = {}
        gt_json = "{}"
        inj_dir = resolved_work / "injections" / sc_id
        mode_name = sc_id.split("__")[2]

        if mode_name == "subgroup_underrepresented":
            inj = inject_subgroup_underrepresented(
                manifest, ds_settings, severity=sev, seed=sc_seed, out_dir=inj_dir, target_group="B"
            )
            overrides = inj.split_parquet_overrides
            gt_json = inj.ground_truth.model_dump_json()
        elif mode_name == "subgroup_flip":
            inj = inject_subgroup_drop(
                manifest, ds_settings, severity=sev, seed=sc_seed, out_dir=inj_dir, mode="label_flip", target_group="B"
            )
            overrides = inj.split_parquet_overrides
            gt_json = inj.ground_truth.model_dump_json()
        elif mode_name == "noisy_labels_uniform":
            inj = inject_noisy_labels(
                manifest, ds_settings, severity=sev, seed=sc_seed, out_dir=inj_dir, mode="uniform"
            )
            overrides = inj.split_parquet_overrides
            gt_json = inj.ground_truth.model_dump_json()
        elif mode_name == "noisy_labels_asymmetric":
            inj = inject_noisy_labels_asymmetric(
                manifest, ds_settings, severity=sev, seed=sc_seed, out_dir=inj_dir
            )
            overrides = inj.split_parquet_overrides
            gt_json = inj.ground_truth.model_dump_json()
        elif mode_name == "data_shift_mean_scale":
            inj = inject_data_shift(
                manifest, ds_settings, severity=sev, seed=sc_seed, out_dir=inj_dir, mode="mean_scale", ledger_dir=resolved_work
            )
            overrides = inj.split_parquet_overrides
            gt_json = inj.ground_truth.model_dump_json()
        elif mode_name == "data_shift_tilt":
            inj = inject_data_shift_tilt(
                manifest, ds_settings, severity=sev, seed=sc_seed, out_dir=inj_dir, ledger_dir=resolved_work
            )
            overrides = inj.split_parquet_overrides
            gt_json = inj.ground_truth.model_dump_json()

        public_overrides = {
            k: v for k, v in overrides.items() if k in {SplitName.TRAIN, SplitName.VALIDATION}
        }

        # Train clean reference model once per (dataset, family, seed)
        clean_key = (ds_name, fam, sc_seed)
        if clean_key not in clean_model_cache:
            tr_clean, _, _ = load_repair_splits(
                manifest, ds_settings, split_parquet_overrides=None, max_rows=50_000, seed=sc_seed
            )
            fcols_clean = [c for c in tr_clean.columns if c not in {ROW_ID_COL, ds_settings.target_column}]
            clean_model_cache[clean_key] = _fit_family_adapter(
                fam,
                tr_clean[fcols_clean],
                tr_clean[ds_settings.target_column].to_numpy(),
                seed=sc_seed,
                n_jobs=resolved_n_jobs,
                fast_mode=(resolved_size == "small"),
            )
        clean_ref_adapter = clean_model_cache[clean_key]

        # Train scenario baseline model on (possibly injected) TRAIN
        train_df, val_df, _ = load_repair_splits(
            manifest, ds_settings, split_parquet_overrides=public_overrides, max_rows=50_000, seed=sc_seed
        )
        _, unshifted_val_df, _ = load_repair_splits(
            manifest, ds_settings, split_parquet_overrides=None, max_rows=50_000, seed=sc_seed
        )
        feat_cols = [c for c in train_df.columns if c not in {ROW_ID_COL, ds_settings.target_column}]
        if mode_name in {"clean", "data_shift_mean_scale", "data_shift_tilt"}:
            base_adapter = clean_ref_adapter
        else:
            base_adapter = _fit_family_adapter(
                fam,
                train_df[feat_cols],
                train_df[ds_settings.target_column].to_numpy(),
                seed=sc_seed,
                n_jobs=resolved_n_jobs,
                fast_mode=(resolved_size == "small"),
            )

        # Detectors on TRAIN + VALIDATION only
        pub_manifest = to_public_manifest(manifest)
        findings: list[Finding] = []
        sg_f = detect_subgroup_drop(
            base_adapter,
            pub_manifest,
            ds_settings,
            app_settings=settings,
            split_parquet_overrides=public_overrides,
            seed=sc_seed,
        )
        if sg_f is not None:
            findings.append(sg_f)
        noise_res = inspect_noisy_labels(
            base_adapter,
            pub_manifest,
            ds_settings,
            app_settings=settings,
            split_parquet_overrides=public_overrides,
            n_jobs=resolved_n_jobs,
            seed=sc_seed,
        )
        if noise_res.finding is not None:
            findings.append(noise_res.finding)
        shift_f = detect_data_shift(
            pub_manifest,
            ds_settings,
            app_settings=settings,
            split_parquet_overrides=public_overrides,
            n_jobs=resolved_n_jobs,
            seed=sc_seed,
        )
        if shift_f is not None:
            findings.append(shift_f)

        findings.sort(key=lambda f: f.severity, reverse=True)
        diagnosis = Diagnosis(findings=tuple(findings))
        available, _ = filter_available_actions(
            catalog, adapter=base_adapter, findings=diagnosis.findings
        )
        # Fast-skip if ALL available actions for this scenario are already cached
        if all((sc_id, s.action_id) in rows_by_key for s in available):
            continue

        y_val = val_df[ds_settings.target_column].to_numpy()
        labels = list(base_adapter.classes_)
        base_pred = base_adapter.classes_[np.argmax(base_adapter.predict_proba(val_df[feat_cols]), axis=1)]
        _, val_binned = _prepare_binned_sensitive_maps(
            train_df, val_df, ds_settings.sensitive_columns, n_bins=settings.detector_subgroup_n_bins
        )
        half_a_mask, half_b_mask = _split_validation_halves(
            y_val, val_df, ds_settings.sensitive_columns, sc_seed
        )

        target_group_hint: str | None = "group=B" if mode_name.startswith("subgroup") else None
        primary_finding = diagnosis.findings[0] if diagnosis.findings else None
        resolved_target_group = (
            primary_finding.affected_group or primary_finding.suspect_concentration_group
            if primary_finding is not None
            else target_group_hint
        )

        materialized, mat_drop = _check_materialized_half_a(
            failure_mode=mode_name,
            y_val=y_val,
            base_pred=base_pred,
            half_a_mask=half_a_mask,
            val_binned=val_binned,
            target_group=target_group_hint,
            clean_ref_adapter=clean_ref_adapter if mode_name.startswith("noisy_labels") else base_adapter,
            clean_val_df=unshifted_val_df,
            shifted_val_df=val_df,
            feature_cols=feat_cols,
            gap_threshold=settings.detector_subgroup_gap_threshold,
            min_group_size=settings.detector_min_group_size,
        )

        base_meta = ModelMetadata(
            model_family=base_adapter.metadata.model_family,
            adapter_level=base_adapter.capability_level,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        )
        ctx = build_context_vector(
            diagnosis,
            base_meta,
            pub_manifest,
            time_used=0.0,
            tried=(),
            settings=settings,
        )

        val_base_acc = float(np.mean(y_val == base_pred))
        half_a_base_acc = float(np.mean(y_val[half_a_mask] == base_pred[half_a_mask]))
        half_b_base_acc = float(np.mean(y_val[half_b_mask] == base_pred[half_b_mask]))

        run_state = RepairRunState()
        findings_json = json.dumps([f.model_dump(mode="json") for f in diagnosis.findings])
        feature_vec_json = json.dumps(list(ctx.feature_vector))

        for spec in available:
            cell_key = (sc_id, spec.action_id)
            if cell_key in rows_by_key:
                continue

            if spec.is_stop:
                row = _build_grid_row(
                    scenario_id=sc_id,
                    dataset_name=ds_name,
                    model_family=fam,
                    adapter_level=base_adapter.capability_level.value,
                    failure_mode=mode_name,
                    severity=sev,
                    seed=sc_seed,
                    materialized=materialized,
                    materialized_drop_half_a=mat_drop,
                    action_spec=spec,
                    status=RepairStatus.OK.value,
                    reason="Keep original model.",
                    time_cost_sec=0.0,
                    val_base_acc=val_base_acc,
                    half_a_base_acc=half_a_base_acc,
                    half_b_base_acc=half_b_base_acc,
                    full_metrics={"targeted": {"delta_accuracy": 0.0}, "overall": {"delta_accuracy": 0.0}, "worst_other_drop": 0.0, "harm_elsewhere": 0.0},
                    half_a_metrics={"targeted": {"delta_accuracy": 0.0}, "overall": {"delta_accuracy": 0.0}, "worst_other_drop": 0.0, "harm_elsewhere": 0.0},
                    half_b_metrics={"targeted": {"delta_accuracy": 0.0}, "overall": {"delta_accuracy": 0.0}, "worst_other_drop": 0.0, "harm_elsewhere": 0.0},
                    reward_half_b=0.0,
                    vault_accepted=False,
                    vault_gain=0.0,
                    vault_harm=0.0,
                    vault_reason="STOP keeps original model.",
                    context_vector_json=feature_vec_json,
                    primary_failure_type=ctx.failure_type.value if diagnosis.findings else "clean",
                    diagnosis_severity=ctx.severity,
                    findings_json=findings_json,
                    ground_truth_json=gt_json,
                )
            else:
                target_failure = (
                    primary_finding.failure_type
                    if primary_finding is not None and primary_finding.failure_type in spec.targets
                    else spec.targets[0]
                )
                matching_finding = next(
                    (f for f in diagnosis.findings if f.failure_type == target_failure),
                    primary_finding,
                )
                repair_action = spec.to_repair_action(target_failure)
                inproc_settings = settings.model_copy(
                    update={"repair_isolation": "inproc", "repair_max_attempts": 100}
                )
                repair_res: RepairResult = execute_repair(
                    repair_action,
                    base_adapter,
                    manifest,
                    ds_settings,
                    run_id=None,
                    app_settings=inproc_settings,
                    run_state=run_state,
                    split_parquet_overrides=public_overrides,
                    finding=matching_finding,
                    diagnosis=diagnosis,
                )

                if repair_res.status == RepairStatus.OK and repair_res.candidate_adapter is not None:
                    cand_adapter = repair_res.candidate_adapter
                    cand_cols = resolve_feature_columns(list(val_df.columns), cand_adapter, ds_settings)
                    cand_pred = cand_adapter.classes_[
                        np.argmax(cand_adapter.predict_proba(val_df[cand_cols]), axis=1)
                    ]
                    full_m = _compute_slice_metrics(
                        y_true=y_val,
                        base_pred=base_pred,
                        cand_pred=cand_pred,
                        labels=labels,
                        val_binned=val_binned,
                        target_group=resolved_target_group,
                        slice_mask=np.ones(len(y_val), dtype=bool),
                        min_group_size=settings.detector_min_group_size,
                    )
                    half_a_m = _compute_slice_metrics(
                        y_true=y_val,
                        base_pred=base_pred,
                        cand_pred=cand_pred,
                        labels=labels,
                        val_binned=val_binned,
                        target_group=resolved_target_group,
                        slice_mask=half_a_mask,
                        min_group_size=settings.detector_min_group_size,
                    )
                    half_b_m = _compute_slice_metrics(
                        y_true=y_val,
                        base_pred=base_pred,
                        cand_pred=cand_pred,
                        labels=labels,
                        val_binned=val_binned,
                        target_group=resolved_target_group,
                        slice_mask=half_b_mask,
                        min_group_size=settings.detector_min_group_size,
                    )
                    reward_b = compute_reward(
                        action=spec,
                        targeted_gain=float(half_b_m["targeted"]["delta_accuracy"]),
                        harm_elsewhere=float(half_b_m["harm_elsewhere"]),
                        time_cost_sec=repair_res.time_cost_sec,
                        app_settings=settings,
                    )
                    ver = verify_repair(
                        original_adapter=base_adapter,
                        candidate_adapter=cand_adapter,
                        manifest=manifest,
                        settings=ds_settings,
                        run_id=f"grid:{manifest.content_hash[:8]}:{sc_id}:{spec.action_id}",
                        vault_access=VaultAccess(ledger_path=resolved_work / "vault_ledger.db"),
                        app_settings=settings,
                        finding=matching_finding,
                        target_group=resolved_target_group,
                        repair_name=spec.repair_name,
                        repair_parameters=spec.parameters,
                        precheck_repair_result=repair_res,
                        split_parquet_overrides=overrides,
                    )
                    v_acc = ver.accepted
                    v_gain = float(ver.targeted_gain)
                    v_harm = float(ver.harm_elsewhere)
                    v_reason = ver.reason
                else:
                    zero_m: dict[str, Any] = {
                        "targeted": {"delta_accuracy": 0.0},
                        "overall": {"delta_accuracy": 0.0},
                        "worst_other_drop": 0.0,
                        "harm_elsewhere": 0.0,
                    }
                    full_m, half_a_m, half_b_m = zero_m, zero_m, zero_m
                    reward_b = compute_reward(
                        action=spec,
                        repair_result=repair_res,
                        app_settings=settings,
                    )
                    v_acc = False
                    v_gain = 0.0
                    v_harm = 0.0
                    v_reason = repair_res.reason or f"Repair {repair_res.status.value}"

                row = _build_grid_row(
                    scenario_id=sc_id,
                    dataset_name=ds_name,
                    model_family=fam,
                    adapter_level=base_adapter.capability_level.value,
                    failure_mode=mode_name,
                    severity=sev,
                    seed=sc_seed,
                    materialized=materialized,
                    materialized_drop_half_a=mat_drop,
                    action_spec=spec,
                    status=repair_res.status.value,
                    reason=repair_res.reason,
                    time_cost_sec=repair_res.time_cost_sec,
                    val_base_acc=val_base_acc,
                    half_a_base_acc=half_a_base_acc,
                    half_b_base_acc=half_b_base_acc,
                    full_metrics=full_m,
                    half_a_metrics=half_a_m,
                    half_b_metrics=half_b_m,
                    reward_half_b=reward_b,
                    vault_accepted=v_acc,
                    vault_gain=v_gain,
                    vault_harm=v_harm,
                    vault_reason=v_reason,
                    context_vector_json=feature_vec_json,
                    primary_failure_type=ctx.failure_type.value if diagnosis.findings else "clean",
                    diagnosis_severity=ctx.severity,
                    findings_json=findings_json,
                    ground_truth_json=gt_json,
                )

            rows_by_key[cell_key] = row
            with journal_path.open("a", encoding="utf-8") as jf:
                jf.write(json.dumps(row, sort_keys=True) + "\n")

        completed_new_scenarios += 1
        _atomic_write_parquet(list(rows_by_key.values()), resolved_out)
        if verbose and (completed_new_scenarios % 5 == 0 or idx == total_scenarios):
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / completed_new_scenarios) * (total_scenarios - idx)
            print(
                f"[grid] [{idx}/{total_scenarios}] {sc_id} cells={len(rows_by_key)} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s"
            )

    all_rows = list(rows_by_key.values())
    _atomic_write_parquet(all_rows, resolved_out)
    return pl.read_parquet(resolved_out) if resolved_out.exists() else pl.DataFrame(all_rows)


def _build_grid_row(
    *,
    scenario_id: str,
    dataset_name: str,
    model_family: str,
    adapter_level: str,
    failure_mode: str,
    severity: float,
    seed: int,
    materialized: bool,
    materialized_drop_half_a: float,
    action_spec: ActionSpec,
    status: str,
    reason: str,
    time_cost_sec: float,
    val_base_acc: float,
    half_a_base_acc: float,
    half_b_base_acc: float,
    full_metrics: dict[str, Any],
    half_a_metrics: dict[str, Any],
    half_b_metrics: dict[str, Any],
    reward_half_b: float,
    vault_accepted: bool,
    vault_gain: float,
    vault_harm: float,
    vault_reason: str,
    context_vector_json: str,
    primary_failure_type: str,
    diagnosis_severity: float,
    findings_json: str,
    ground_truth_json: str,
) -> dict[str, Any]:
    return {
        "schema_version": GRID_SCHEMA_VERSION,
        "scenario_id": scenario_id,
        "dataset_name": dataset_name,
        "model_family": model_family,
        "adapter_level": adapter_level,
        "failure_mode": failure_mode,
        "severity": float(severity),
        "seed": seed,
        "materialized": materialized,
        "materialized_drop_half_a": float(materialized_drop_half_a),
        "action_id": action_spec.action_id,
        "repair_name": action_spec.repair_name or STOP_ACTION_ID,
        "is_stop": action_spec.is_stop,
        "required_level": action_spec.required_level.value if action_spec.required_level else "none",
        "action_targets_json": json.dumps([t.value for t in action_spec.targets]),
        "status": status,
        "reason": reason,
        "time_cost_sec": round(float(time_cost_sec), 6),
        "val_base_acc": round(float(val_base_acc), 6),
        "half_a_base_acc": round(float(half_a_base_acc), 6),
        "half_b_base_acc": round(float(half_b_base_acc), 6),
        "val_full_target_gain": float(full_metrics["targeted"]["delta_accuracy"]),
        "val_full_overall_gain": float(full_metrics["overall"]["delta_accuracy"]),
        "val_full_worst_other_drop": float(full_metrics["worst_other_drop"]),
        "val_half_a_target_gain": float(half_a_metrics["targeted"]["delta_accuracy"]),
        "val_half_a_overall_gain": float(half_a_metrics["overall"]["delta_accuracy"]),
        "val_half_a_worst_other_drop": float(half_a_metrics["worst_other_drop"]),
        "val_half_b_target_gain": float(half_b_metrics["targeted"]["delta_accuracy"]),
        "val_half_b_overall_gain": float(half_b_metrics["overall"]["delta_accuracy"]),
        "val_half_b_worst_other_drop": float(half_b_metrics["worst_other_drop"]),
        "val_half_b_harm_elsewhere": float(half_b_metrics["harm_elsewhere"]),
        "reward_half_b": float(reward_half_b),
        "vault_accepted": vault_accepted,
        "vault_gain": float(vault_gain),
        "vault_harm": float(vault_harm),
        "vault_reason": vault_reason,
        "context_vector_json": context_vector_json,
        "primary_failure_type": primary_failure_type,
        "diagnosis_severity": float(diagnosis_severity),
        "findings_json": findings_json,
        "ground_truth_json": ground_truth_json,
    }
