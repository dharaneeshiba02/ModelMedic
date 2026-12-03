"""Detector scoring harness across failure injectors, severities, datasets, and models.

Why VAULT and TEST isolation rules apply here:
    Scoring evaluates detectors solely through `PublicSplitManifest` and TRAIN /
    VALIDATION overrides. It never reads VAULT or TEST data when scoring detectors.
"""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import create_four_way_split, load_split_lazy, to_public_manifest
from modelmedic.detectors._shared import resolve_feature_columns, scan_public_split_lazy
from modelmedic.detectors.noise_detector import inspect_noisy_labels
from modelmedic.detectors.shift_detector import ShiftInspectionResult, inspect_data_shift
from modelmedic.detectors.subgroup_detector import inspect_subgroups
from modelmedic.injectors.data_shift import inject_data_shift
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import inject_subgroup_drop
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    InjectionResult,
    ModelMetadata,
    PublicSplitManifest,
    SplitManifest,
    SplitName,
    TaskType,
)

ScenarioFailureType = Literal["subgroup_drop", "noisy_labels", "data_shift", "clean"]
DEFAULT_SEVERITIES: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50, 0.70)
DEFAULT_DATASETS: tuple[str, ...] = ("synth_binary", "synth_multiclass", "sklearn_breast_cancer")
DEFAULT_MODELS: tuple[str, ...] = ("logreg", "random_forest", "hist_gbm")
GAP_BUCKETS: tuple[str, ...] = ("<0.03", "0.03-0.05", "0.05-0.10", "0.10-0.20", ">0.20")


class DetectorScenario(BaseModel):
    """One scenario cell specification for `score_detectors`."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    dataset_name: str
    failure_type: ScenarioFailureType
    severity: float = Field(ge=0.0, le=1.0)
    model_family: str
    seed: int


class DetectorScoreSummary(BaseModel):
    """Aggregate benchmark summary computed over per-cell detector scoring results."""

    model_config = ConfigDict(frozen=True)

    n_cells_completed: int
    budget_exhausted: bool
    elapsed_total_sec: float
    power_curve: dict[str, dict[str, float]]
    min_severity_80pct: dict[str, float | None]
    subgroup_power_by_realized_gap: dict[str, dict[str, dict[str, float]]]
    subgroup_catch_rate_above_threshold: dict[str, float | int | None]
    clean_false_positives: dict[str, dict[str, float]]
    cross_trigger_matrix: dict[str, dict[str, float]]
    noise_vs_subgroup_concentration: dict[str, dict[str, float | int | None]]
    noise_rate_by_severity: dict[str, dict[str, Any]]
    localization: dict[str, float | None]
    timing_sec: dict[str, dict[str, float]]


def _wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n))) / denom
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def _gap_bucket_label(gap: float) -> str:
    if gap < 0.03:
        return "<0.03"
    if gap < 0.05:
        return "0.03-0.05"
    if gap < 0.10:
        return "0.05-0.10"
    if gap <= 0.20:
        return "0.10-0.20"
    return ">0.20"


def build_detector_scenario_grid(
    *,
    full_grid: bool | None = None,
    app_settings: AppSettings | None = None,
    severities: Sequence[float] = DEFAULT_SEVERITIES,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    model_families: Sequence[str] | None = None,
    n_seeds: int = 5,
    base_seed: int = 100,
) -> list[DetectorScenario]:
    """Build either a fast test grid or the full cross-product scoring grid."""
    if full_grid is None:
        env_flag = os.getenv("DETECTOR_SCORING_FULL_GRID", "").strip().lower() in {"1", "true", "yes"}
        use_full = app_settings.detector_scoring_full_grid if app_settings else env_flag
    else:
        use_full = full_grid

    if model_families is not None:
        models = list(model_families)
    else:
        models = list(DEFAULT_MODELS)
        if use_full:
            try:
                import xgboost  # noqa: F401

                models.append("xgboost")
            except ImportError:
                pass

    failure_types: tuple[Literal["subgroup_drop", "noisy_labels", "data_shift"], ...] = (
        "subgroup_drop",
        "noisy_labels",
        "data_shift",
    )
    scenarios: list[DetectorScenario] = []

    if use_full:
        # Ensure >= 150 clean cells across all datasets & model families, placed first.
        n_clean_per_pair = max(n_seeds, int(np.ceil(156 / max(1, len(datasets) * len(models)))))
        for ds in datasets:
            for mf in models:
                for c_idx in range(n_clean_per_pair):
                    c_seed = base_seed + 500 + c_idx
                    scenarios.append(
                        DetectorScenario(
                            scenario_id=f"{ds}_{mf}_clean_s{c_seed}",
                            dataset_name=ds,
                            failure_type="clean",
                            severity=0.0,
                            model_family=mf,
                            seed=c_seed,
                        )
                    )
        for ds in datasets:
            for mf in models:
                for seed_off in range(n_seeds):
                    seed = base_seed + seed_off
                    for ft in failure_types:
                        for sev in severities:
                            scenarios.append(
                                DetectorScenario(
                                    scenario_id=f"{ds}_{mf}_{ft}_{sev:.2f}_s{seed}",
                                    dataset_name=ds,
                                    failure_type=ft,
                                    severity=float(sev),
                                    model_family=mf,
                                    seed=seed,
                                )
                            )
        return scenarios

    # Compact default grid: 5 seeds x 5 severities x 3 failure types + 21 clean cells across datasets & models.
    idx = 0
    for ft in failure_types:
        for sev in severities:
            for seed_off in range(n_seeds):
                ds = datasets[idx % len(datasets)]
                mf = models[idx % len(models)]
                seed = base_seed + seed_off
                scenarios.append(
                    DetectorScenario(
                        scenario_id=f"{ds}_{mf}_{ft}_{sev:.2f}_s{seed}_{idx}",
                        dataset_name=ds,
                        failure_type=ft,
                        severity=float(sev),
                        model_family=mf,
                        seed=seed,
                    )
                )
                idx += 1

    n_clean = max(21, n_seeds * len(datasets))
    for c_idx in range(n_clean):
        ds = datasets[c_idx % len(datasets)]
        mf = models[(c_idx // len(datasets)) % len(models)]
        seed = base_seed + 500 + c_idx
        scenarios.append(
            DetectorScenario(
                scenario_id=f"{ds}_{mf}_clean_s{seed}",
                dataset_name=ds,
                failure_type="clean",
                severity=0.0,
                model_family=mf,
                seed=seed,
            )
        )
    return scenarios


def _prepare_dataset_split(
    dataset_name: str,
    seed: int,
    root_dir: Path,
) -> tuple[SplitManifest, DatasetSettings]:
    ds_dir = root_dir / "datasets" / f"{dataset_name}_s{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if dataset_name == "synth_binary":
        n_rows = 1000
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.55, 0.45])
        y = ((x0 + 0.8 * x1 + 0.2 * x2) > 0).astype(int)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "synth_multiclass":
        n_rows = 1200
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.55, 0.45])
        score = x0 + 0.8 * x1 + 0.2 * x2
        y = np.where(score < -0.45, 0, np.where(score < 0.45, 1, 2))
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "sklearn_breast_cancer":
        bunch: Any = load_breast_cancer()
        X_full = np.asarray(bunch.data, dtype=np.float64)[:, :8]
        y_arr = np.asarray(bunch.target, dtype=int)
        group_arr = np.empty(len(y_arr), dtype=object)
        for cls_val in np.unique(y_arr):
            pos = np.flatnonzero(y_arr == cls_val)
            rng.shuffle(pos)
            group_arr[pos[::2]] = "A"
            group_arr[pos[1::2]] = "B"
        cols: dict[str, Any] = {f"f{i}": X_full[:, i] for i in range(X_full.shape[1])}
        cols["group"] = group_arr.tolist()
        cols["target"] = y_arr.tolist()
        df = pl.DataFrame(cols)
    else:
        raise ValueError(f"Unknown scoring dataset_name: {dataset_name!r}")

    raw_pq = ds_dir / "raw.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, ds_dir / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, ds_dir / "splits", seed=seed)
    return manifest, settings


def _fit_model_adapter(
    train_pd: pd.DataFrame,
    settings: DatasetSettings,
    model_family: str,
    seed: int,
) -> ModelAdapter:
    excluded = {ROW_ID_COL, settings.target_column}
    if settings.id_column:
        excluded.add(settings.id_column)
    feat_cols = [c for c in train_pd.columns if c not in excluded]
    num_cols = [c for c in feat_cols if c not in settings.sensitive_columns]
    cat_cols = [c for c in settings.sensitive_columns if c in feat_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline([("scaler", StandardScaler())])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    pre = ColumnTransformer(transformers=transformers, remainder="drop")

    if model_family == "logreg":
        est: Any = LogisticRegression(max_iter=500, random_state=seed)
    elif model_family == "random_forest":
        est = RandomForestClassifier(n_estimators=40, random_state=seed, n_jobs=1)
    elif model_family == "hist_gbm":
        est = HistGradientBoostingClassifier(max_depth=4, max_iter=40, random_state=seed)
    elif model_family == "xgboost":
        from xgboost import XGBClassifier

        est = XGBClassifier(
            n_estimators=40,
            max_depth=4,
            learning_rate=0.1,
            n_jobs=1,
            random_state=seed,
            eval_metric="logloss",
        )
    else:
        raise ValueError(f"Unsupported scoring model_family: {model_family!r}")

    pipe = Pipeline([("pre", pre), ("clf", est)])
    X_tr = train_pd[feat_cols]
    y_tr = train_pd[settings.target_column].to_numpy()
    pipe.fit(X_tr, y_tr)
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    return SklearnAdapter(pipe, meta)


def _apply_scenario_injection(
    manifest: SplitManifest,
    settings: DatasetSettings,
    scenario: DetectorScenario,
    inj_dir: Path,
) -> InjectionResult | None:
    if scenario.failure_type == "clean":
        return None
    if scenario.failure_type == "subgroup_drop":
        return inject_subgroup_drop(manifest, settings, scenario.severity, scenario.seed, inj_dir)
    if scenario.failure_type == "noisy_labels":
        return inject_noisy_labels(manifest, settings, scenario.severity, scenario.seed, inj_dir)
    if scenario.failure_type == "data_shift":
        return inject_data_shift(
            manifest,
            settings,
            scenario.severity,
            scenario.seed,
            inj_dir,
            scenario_id=scenario.scenario_id,
        )
    raise ValueError(f"Unsupported failure_type: {scenario.failure_type}")


def _compute_realized_subgroup_gap(
    adapter: ModelAdapter,
    pub_manifest: PublicSplitManifest,
    pub_overrides: dict[SplitName, Path],
    settings: DatasetSettings,
    sens_col: str,
    target_subgroup: object,
) -> tuple[float, int]:
    """Compute true validation accuracy gap (overall - target_subgroup) via VALIDATION only."""
    val_df = (
        scan_public_split_lazy(pub_manifest, SplitName.VALIDATION, pub_overrides)
        .sort(ROW_ID_COL)
        .collect(engine="streaming")
        .to_pandas()
    )
    feat_cols = resolve_feature_columns(list(val_df.columns), adapter, settings)
    proba = adapter.predict_proba(val_df[feat_cols])
    y_pred = adapter.classes_[np.argmax(proba, axis=1)]
    y_true = val_df[settings.target_column].to_numpy()
    correct = (y_true == y_pred).astype(np.float64)
    overall_acc = float(np.mean(correct))
    grp_mask = (val_df[sens_col] == target_subgroup).to_numpy()
    grp_size = int(np.sum(grp_mask))
    if grp_size == 0:
        return 0.0, 0
    grp_acc = float(np.mean(correct[grp_mask]))
    return round(overall_acc - grp_acc, 6), grp_size


def summarize_detector_scores(
    df: pd.DataFrame,
    *,
    budget_exhausted: bool = False,
    elapsed_total_sec: float = 0.0,
    gap_threshold: float = 0.05,
    min_group_size: int = 30,
) -> DetectorScoreSummary:
    """Compute all required detector evaluation summaries from a scoring DataFrame."""
    if df.empty:
        return DetectorScoreSummary(
            n_cells_completed=0,
            budget_exhausted=budget_exhausted,
            elapsed_total_sec=round(elapsed_total_sec, 3),
            power_curve={"subgroup_drop": {}, "noisy_labels": {}, "data_shift": {}},
            min_severity_80pct={"subgroup_drop": None, "noisy_labels": None, "data_shift": None},
            subgroup_power_by_realized_gap={},
            subgroup_catch_rate_above_threshold={"caught": 0, "eligible": 0, "rate": None},
            clean_false_positives={
                det: {"fp": 0.0, "n": 0.0, "rate": 0.0, "wilson_ci_lower": 0.0, "wilson_ci_upper": 0.0}
                for det in ("subgroup", "noise", "shift")
            },
            cross_trigger_matrix={
                ft: {"subgroup": 0.0, "noise": 0.0, "shift": 0.0}
                for ft in ("subgroup_drop", "noisy_labels", "data_shift")
            },
            noise_vs_subgroup_concentration={},
            noise_rate_by_severity={},
            localization={
                "subgroup_localization_rate": None,
                "noise_rate_mae_valid_range": None,
                "noise_top_k_precision": None,
                "shift_feature_precision": None,
                "shift_feature_recall": None,
            },
            timing_sec={
                det: {"median": 0.0, "max": 0.0} for det in ("subgroup", "noise", "shift")
            },
        )

    # 1. Power curve + smallest severity reaching >= 80% detection rate
    power_curve: dict[str, dict[str, float]] = {}
    min_sev_80: dict[str, float | None] = {}
    detector_col = {
        "subgroup_drop": "subgroup_fired",
        "noisy_labels": "noise_fired",
        "data_shift": "shift_fired",
    }
    for ft, fired_col in detector_col.items():
        sub = df[df["failure_type"] == ft]
        curve: dict[str, float] = {}
        first_80: float | None = None
        for sev in sorted(sub["severity"].unique().tolist()):
            grp = sub[sub["severity"] == sev]
            rate = float(grp[fired_col].mean())
            curve[f"{sev:.2f}"] = round(rate, 4)
            if first_80 is None and rate >= 0.80:
                first_80 = float(sev)
        power_curve[ft] = curve
        min_sev_80[ft] = first_80

    # 1b. Subgroup power by realized validation accuracy gap bucket per model family + overall catch rate
    sg_df = df[df["failure_type"] == "subgroup_drop"].copy()
    sg_power_buckets: dict[str, dict[str, dict[str, float]]] = {}
    if not sg_df.empty and "realized_subgroup_gap" in sg_df.columns:
        families = [*sorted(sg_df["model_family"].unique().tolist()), "all"]
        for fam in families:
            fam_df = sg_df if fam == "all" else sg_df[sg_df["model_family"] == fam]
            fam_buckets: dict[str, dict[str, float]] = {}
            for bucket in GAP_BUCKETS:
                b_df = fam_df[fam_df["realized_gap_bucket"] == bucket]
                if len(b_df) > 0:
                    fam_buckets[bucket] = {
                        "rate": round(float(b_df["subgroup_fired"].mean()), 4),
                        "n": float(len(b_df)),
                    }
            sg_power_buckets[fam] = fam_buckets

        eligible_real = sg_df[
            (sg_df["realized_subgroup_gap"] > gap_threshold)
            & (sg_df["realized_group_val_size"] >= min_group_size)
        ]
        n_el = len(eligible_real)
        n_caught = int(eligible_real["subgroup_fired"].sum()) if n_el > 0 else 0
        catch_summary: dict[str, float | int | None] = {
            "caught": n_caught,
            "eligible": n_el,
            "rate": round(float(n_caught / n_el), 4) if n_el > 0 else None,
            "gap_threshold": gap_threshold,
            "min_group_size": min_group_size,
        }
    else:
        catch_summary = {"caught": 0, "eligible": 0, "rate": None}

    # 2. Clean false-positive rate per detector + 95% Wilson CI
    clean_df = df[df["failure_type"] == "clean"]
    n_clean = len(clean_df)
    clean_fp: dict[str, dict[str, float]] = {}
    for det_name, col in (
        ("subgroup", "subgroup_fired"),
        ("noise", "noise_fired"),
        ("shift", "shift_fired"),
    ):
        k = int(clean_df[col].sum()) if n_clean > 0 else 0
        rate = float(k / n_clean) if n_clean > 0 else 0.0
        w_lo, w_hi = _wilson_interval(k, n_clean)
        clean_fp[det_name] = {
            "fp": float(k),
            "n": float(n_clean),
            "rate": round(rate, 6),
            "wilson_ci_lower": w_lo,
            "wilson_ci_upper": w_hi,
        }

    # 3. 3x3 cross-triggering matrix & noise suspect concentration separation
    cross_matrix: dict[str, dict[str, float]] = {}
    for ft in ("subgroup_drop", "noisy_labels", "data_shift"):
        sub = df[df["failure_type"] == ft]
        if len(sub) == 0:
            cross_matrix[ft] = {"subgroup": 0.0, "noise": 0.0, "shift": 0.0}
        else:
            cross_matrix[ft] = {
                "subgroup": round(float(sub["subgroup_fired"].mean()), 4),
                "noise": round(float(sub["noise_fired"].mean()), 4),
                "shift": round(float(sub["shift_fired"].mean()), 4),
            }

    conc_compare: dict[str, dict[str, float | int | None]] = {}
    if "noise_suspect_concentration" in df.columns:
        for ft in ("subgroup_drop", "noisy_labels"):
            sub = df[
                (df["failure_type"] == ft)
                & (df["noise_fired"])
                & (df["noise_suspect_concentration"].notna())
            ]
            if len(sub) > 0:
                excess = sub["noise_suspect_concentration"] - sub["noise_suspect_chance_share"]
                sig_frac = float((sub["noise_suspect_p_value"] < 0.01).mean())
                conc_compare[ft] = {
                    "n": len(sub),
                    "mean_concentration": round(float(sub["noise_suspect_concentration"].mean()), 4),
                    "mean_excess_over_chance": round(float(excess.mean()), 4),
                    "frac_p_lt_0_01": round(sig_frac, 4),
                }
            else:
                conc_compare[ft] = {
                    "n": 0,
                    "mean_concentration": None,
                    "mean_excess_over_chance": None,
                    "frac_p_lt_0_01": None,
                }

    # 4. Per-severity noise error (marking >= 0.50 outside valid range) & localization metrics
    nl_sub = df[df["failure_type"] == "noisy_labels"]
    noise_by_sev: dict[str, dict[str, Any]] = {}
    for sev in sorted(nl_sub["severity"].unique().tolist()):
        grp = nl_sub[nl_sub["severity"] == sev]
        mean_true = float(grp["noise_rate_true"].mean())
        mean_est = float(grp["noise_rate_est"].mean())
        mae = float(grp["noise_rate_abs_error"].mean())
        fired_grp = grp[grp["noise_fired"]]
        top_k_p = (
            round(float(fired_grp["noise_top_k_precision"].mean()), 4)
            if len(fired_grp) > 0
            else None
        )
        outside = sev >= 0.50 or mean_true >= 0.50
        noise_by_sev[f"{sev:.2f}"] = {
            "n": len(grp),
            "mean_true_rate": round(mean_true, 4),
            "mean_est_rate": round(mean_est, 4),
            "mae": round(mae, 4),
            "top_k_precision": top_k_p,
            "outside_valid_range": bool(outside),
            "range_note": (
                "outside valid range (flip rate >= 0.50 flips majority class)"
                if outside
                else "within valid range (< 0.50)"
            ),
        }

    nl_valid = nl_sub[nl_sub["severity"] < 0.50]
    nl_det_valid = nl_valid[nl_valid["noise_fired"]]
    sg_det = df[(df["failure_type"] == "subgroup_drop") & (df["subgroup_fired"])]
    ds_det = df[(df["failure_type"] == "data_shift") & (df["shift_fired"])]

    localization: dict[str, float | None] = {
        "subgroup_localization_rate": (
            round(float(sg_det["subgroup_localized"].mean()), 4) if len(sg_det) > 0 else None
        ),
        "noise_rate_mae_valid_range": (
            round(float(nl_valid["noise_rate_abs_error"].mean()), 4) if len(nl_valid) > 0 else None
        ),
        "noise_top_k_precision_valid_range": (
            round(float(nl_det_valid["noise_top_k_precision"].mean()), 4)
            if len(nl_det_valid) > 0
            else None
        ),
        "shift_feature_precision": (
            round(float(ds_det["shift_feature_precision"].mean()), 4) if len(ds_det) > 0 else None
        ),
        "shift_feature_recall": (
            round(float(ds_det["shift_feature_recall"].mean()), 4) if len(ds_det) > 0 else None
        ),
    }

    # 5. Median and max detection time per detector
    timing_sec: dict[str, dict[str, float]] = {}
    for det_name, t_col in (
        ("subgroup", "subgroup_time_sec"),
        ("noise", "noise_time_sec"),
        ("shift", "shift_time_sec"),
    ):
        vals = df[t_col].to_numpy(dtype=float) if len(df) > 0 else np.array([0.0])
        timing_sec[det_name] = {
            "median": round(float(np.median(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    return DetectorScoreSummary(
        n_cells_completed=len(df),
        budget_exhausted=budget_exhausted,
        elapsed_total_sec=round(elapsed_total_sec, 3),
        power_curve=power_curve,
        min_severity_80pct=min_sev_80,
        subgroup_power_by_realized_gap=sg_power_buckets,
        subgroup_catch_rate_above_threshold=catch_summary,
        clean_false_positives=clean_fp,
        cross_trigger_matrix=cross_matrix,
        noise_vs_subgroup_concentration=conc_compare,
        noise_rate_by_severity=noise_by_sev,
        localization=localization,
        timing_sec=timing_sec,
    )


def format_detector_score_summary(summary: DetectorScoreSummary) -> str:
    """Format a plain-text report from `DetectorScoreSummary`."""
    lines = [
        f"Cells completed: {summary.n_cells_completed} "
        f"(budget_exhausted={summary.budget_exhausted}, elapsed={summary.elapsed_total_sec:.2f}s)",
        "1. Power curves & smallest severity >= 80%:",
    ]
    for ft, curve in summary.power_curve.items():
        lines.append(f"   - {ft}: {curve} | min_sev>=80%: {summary.min_severity_80pct[ft]}")
    lines.append(
        f"   - Subgroup catch rate when realized_gap > {summary.subgroup_catch_rate_above_threshold.get('gap_threshold')} "
        f"AND group_size >= {summary.subgroup_catch_rate_above_threshold.get('min_group_size')}: "
        f"{summary.subgroup_catch_rate_above_threshold}"
    )
    lines.append("   - Subgroup detection rate by realized-gap bucket & model family:")
    for fam, buckets in summary.subgroup_power_by_realized_gap.items():
        lines.append(f"     * {fam}: {buckets}")
    lines.append("2. Clean false positives (95% Wilson CI):")
    for det, stats in summary.clean_false_positives.items():
        lines.append(
            f"   - {det}: {int(stats['fp'])}/{int(stats['n'])} ({stats['rate']:.1%}) "
            f"[{stats['wilson_ci_lower']:.1%}, {stats['wilson_ci_upper']:.1%}]"
        )
    lines.append("3. Cross-trigger matrix (row=injected, col=fired):")
    for ft, row in summary.cross_trigger_matrix.items():
        lines.append(f"   - {ft}: {row}")
    lines.append(f"   - Noise suspect concentration separation: {summary.noise_vs_subgroup_concentration}")
    lines.append("4. Noise rate error by severity:")
    for sev_k, stats in summary.noise_rate_by_severity.items():
        lines.append(f"   - sev={sev_k}: {stats}")
    lines.append(f"   - Localization summary: {summary.localization}")
    lines.append(f"5. Timing (sec): {summary.timing_sec}")
    return "\n".join(lines)


def score_detectors(
    scenarios: Sequence[DetectorScenario] | None = None,
    *,
    app_settings: AppSettings | None = None,
    work_dir: Path | None = None,
    output_csv_path: Path | None = None,
    time_budget_sec: float | None = None,
    full_grid: bool | None = None,
) -> pd.DataFrame:
    """Run subgroup, noise, and shift detectors across scenarios and return per-cell DataFrame.

    Reads TRAIN and VALIDATION only via `PublicSplitManifest`; never touches VAULT or TEST.
    """
    resolved_budget = (
        time_budget_sec
        if time_budget_sec is not None
        else (app_settings.detector_scoring_time_budget_sec if app_settings else 300.0)
    )
    data_root = app_settings.data_dir if app_settings else Path("data")
    csv_path = output_csv_path if output_csv_path is not None else (data_root / "detector_scores.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    scenario_list = (
        list(scenarios)
        if scenarios is not None
        else build_detector_scenario_grid(full_grid=full_grid, app_settings=app_settings)
    )

    t_start = time.perf_counter()
    budget_exhausted = False
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        scratch_dir = work_dir if work_dir is not None else Path(tmp_dir_str)
        scratch_dir.mkdir(parents=True, exist_ok=True)

        ds_cache: dict[tuple[str, int], tuple[SplitManifest, DatasetSettings]] = {}
        inj_cache: dict[tuple[str, str, float, int], InjectionResult | None] = {}
        shift_cache: dict[tuple[str, str, float, int], tuple[ShiftInspectionResult, float]] = {}

        for sc in scenario_list:
            if (time.perf_counter() - t_start) >= resolved_budget:
                budget_exhausted = True
                break

            ds_key = (sc.dataset_name, sc.seed)
            if ds_key not in ds_cache:
                ds_cache[ds_key] = _prepare_dataset_split(sc.dataset_name, sc.seed, scratch_dir)
            manifest, settings = ds_cache[ds_key]
            pub_manifest = to_public_manifest(manifest)

            inj_key = (sc.dataset_name, sc.failure_type, sc.severity, sc.seed)
            if inj_key not in inj_cache:
                inj_dir = (
                    scratch_dir
                    / "inj"
                    / f"{sc.dataset_name}_{sc.failure_type}_{sc.severity:.2f}_{sc.seed}"
                )
                inj_cache[inj_key] = _apply_scenario_injection(manifest, settings, sc, inj_dir)
            inj = inj_cache[inj_key]

            raw_overrides = inj.split_parquet_overrides if inj is not None else {}
            pub_overrides = {
                k: v for k, v in raw_overrides.items() if k in {SplitName.TRAIN, SplitName.VALIDATION}
            }
            if SplitName.TRAIN in pub_overrides:
                train_pd = pl.read_parquet(pub_overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
            else:
                train_pd = (
                    load_split_lazy(manifest, SplitName.TRAIN)
                    .sort(ROW_ID_COL)
                    .collect(engine="streaming")
                    .to_pandas()
                )

            adapter = _fit_model_adapter(train_pd, settings, sc.model_family, sc.seed)

            t0 = time.perf_counter()
            sg_rep = inspect_subgroups(
                adapter,
                pub_manifest,
                settings,
                app_settings=app_settings,
                split_parquet_overrides=pub_overrides,
                seed=sc.seed,
            )
            sg_sec = time.perf_counter() - t0

            t0 = time.perf_counter()
            nl_rep = inspect_noisy_labels(
                adapter,
                pub_manifest,
                settings,
                app_settings=app_settings,
                split_parquet_overrides=pub_overrides,
                seed=sc.seed,
            )
            nl_sec = time.perf_counter() - t0

            # shift_detector uses features only (no model), so identical splits reuse its output
            if inj_key not in shift_cache:
                t0 = time.perf_counter()
                sh_res = inspect_data_shift(
                    pub_manifest,
                    settings,
                    app_settings=app_settings,
                    split_parquet_overrides=pub_overrides,
                    seed=sc.seed,
                )
                shift_cache[inj_key] = (sh_res, time.perf_counter() - t0)
            sh_rep, sh_sec = shift_cache[inj_key]

            # Per-cell realized gaps & localization metrics
            sg_localized: bool | None = None
            realized_gap: float | None = None
            realized_val_size: int | None = None
            realized_bucket: str | None = None

            nl_true_rate: float | None = None
            nl_abs_err: float | None = None
            nl_top_k_prec: float | None = None

            sh_prec: float | None = None
            sh_rec: float | None = None

            if sc.failure_type == "subgroup_drop" and inj is not None:
                sens_col = str(inj.ground_truth.details["sensitive_column"])
                tgt_grp = inj.ground_truth.details["affected_subgroup"]
                expected_grp = f"{sens_col}={tgt_grp}"
                sg_localized = (
                    sg_rep.primary_finding is not None
                    and sg_rep.primary_finding.affected_group == expected_grp
                )
                ev = sg_rep.group_evaluations.get(expected_grp)
                if ev is not None and ev.accuracy is not None:
                    realized_gap = round(float(sg_rep.overall_metrics["accuracy"] - ev.accuracy), 6)
                    realized_val_size = ev.val_size
                else:
                    realized_gap, realized_val_size = _compute_realized_subgroup_gap(
                        adapter=adapter,
                        pub_manifest=pub_manifest,
                        pub_overrides=pub_overrides,
                        settings=settings,
                        sens_col=sens_col,
                        target_subgroup=tgt_grp,
                    )
                realized_bucket = _gap_bucket_label(realized_gap)
            elif sc.failure_type == "noisy_labels" and inj is not None:
                nl_true_rate = float(inj.ground_truth.details["actual_noise_rate"])
                nl_abs_err = abs(nl_rep.estimated_noise_rate - nl_true_rate)
                gt_ids = set(inj.ground_truth.details["affected_row_ids"])
                top_k = max(1, min(len(nl_rep.suspect_row_ids), len(gt_ids)))
                if nl_rep.suspect_row_ids:
                    hits = sum(1 for rid in nl_rep.suspect_row_ids[:top_k] if rid in gt_ids)
                    nl_top_k_prec = hits / top_k
                else:
                    nl_top_k_prec = 0.0
            elif sc.failure_type == "data_shift" and inj is not None:
                true_cols = set(inj.ground_truth.details["shifted_columns"])
                pred_cols = set(sh_rep.shifted_features)
                sh_prec = len(pred_cols & true_cols) / len(pred_cols) if pred_cols else 0.0
                sh_rec = len(pred_cols & true_cols) / len(true_cols) if true_cols else 0.0

            rows.append(
                {
                    "scenario_id": sc.scenario_id,
                    "dataset": sc.dataset_name,
                    "failure_type": sc.failure_type,
                    "severity": sc.severity,
                    "model_family": sc.model_family,
                    "seed": sc.seed,
                    "subgroup_fired": sg_rep.primary_finding is not None,
                    "noise_fired": nl_rep.finding is not None,
                    "shift_fired": sh_rep.finding is not None,
                    "subgroup_time_sec": round(sg_sec, 6),
                    "noise_time_sec": round(nl_sec, 6),
                    "shift_time_sec": round(sh_sec, 6),
                    "total_time_sec": round(sg_sec + nl_sec + sh_sec, 6),
                    "subgroup_localized": sg_localized,
                    "realized_subgroup_gap": realized_gap,
                    "realized_group_val_size": realized_val_size,
                    "realized_gap_bucket": realized_bucket,
                    "noise_rate_est": round(nl_rep.estimated_noise_rate, 6),
                    "noise_rate_true": round(nl_true_rate, 6) if nl_true_rate is not None else None,
                    "noise_rate_abs_error": round(nl_abs_err, 6) if nl_abs_err is not None else None,
                    "noise_top_k_precision": (
                        round(nl_top_k_prec, 6) if nl_top_k_prec is not None else None
                    ),
                    "noise_suspect_top_group": nl_rep.suspect_top_group,
                    "noise_suspect_concentration": nl_rep.suspect_group_concentration,
                    "noise_suspect_chance_share": nl_rep.suspect_group_chance_rate,
                    "noise_suspect_p_value": nl_rep.suspect_group_p_value,
                    "shift_feature_precision": round(sh_prec, 6) if sh_prec is not None else None,
                    "shift_feature_recall": round(sh_rec, 6) if sh_rec is not None else None,
                    "shift_domain_auc": sh_rep.domain_auc,
                    "vault_touched": False,
                }
            )

    elapsed_total = time.perf_counter() - t_start
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    gap_thr = app_settings.detector_subgroup_gap_threshold if app_settings else 0.05
    min_sz = app_settings.detector_min_group_size if app_settings else 30
    summary = summarize_detector_scores(
        df,
        budget_exhausted=budget_exhausted,
        elapsed_total_sec=elapsed_total,
        gap_threshold=gap_thr,
        min_group_size=min_sz,
    )
    df.attrs["summary"] = summary.model_dump()
    df.attrs["csv_path"] = str(csv_path)
    return df
