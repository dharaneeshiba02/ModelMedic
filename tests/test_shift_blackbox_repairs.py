"""Tests for Group C4 shift (`ImportanceReweightRepair`) and black-box (`ThresholdPostProcessRepair`) repairs."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.catboost_adapter import CatBoostClassifierAdapter
from modelmedic.adapters.lightgbm_adapter import LightGBMClassifierAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.adapters.xgboost_adapter import XGBoostClassifierAdapter, build_xgboost_adapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.splits import (
    VaultAccess,
    create_four_way_split,
    load_split_manifest,
    to_public_manifest,
)
from modelmedic.detectors.shift_detector import (
    inspect_data_shift,
    measure_shift_accuracy_drop,
)
from modelmedic.injectors.data_shift import inject_data_shift, inject_data_shift_tilt
from modelmedic.injectors.subgroup_drop import inject_subgroup_underrepresented
from modelmedic.repairs import (
    DEFAULT_REGISTRY,
    ImportanceReweightRepair,
    ThresholdAdjustedAdapter,
    ThresholdPostProcessRepair,
    compute_importance_weights,
)
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    FailureType,
    ModelMetadata,
    RepairStatus,
    SplitManifest,
    SplitName,
    TaskType,
)


def _public_overrides(overrides: dict[SplitName, Path] | None) -> dict[SplitName, Path]:
    if not overrides:
        return {}
    return {k: v for k, v in overrides.items() if k in {SplitName.TRAIN, SplitName.VALIDATION}}


def _build_c4_dataset(
    dataset_name: str,
    seed: int,
    root_dir: Path,
) -> tuple[SplitManifest, DatasetSettings]:
    ds_dir = root_dir / f"{dataset_name}_s{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if dataset_name == "synth_binary_c4":
        n_rows = 1000
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        # Nonlinear + subgroup interaction so importance weights and thresholds affect fit
        logit = np.where(
            group == "A",
            x0 + 0.7 * x1 + 0.4 * (x0 ** 2 - 1.0) + 0.2 * x2,
            -1.1 * x0 + 0.8 * x1 + 0.2 * x2,
        )
        y = (logit > 0.0).astype(int)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "synth_multiclass_c4":
        n_rows = 1100
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        score = np.where(
            group == "A",
            x0 + 0.8 * x1 + 0.35 * (x1 ** 2 - 1.0) + 0.2 * x2,
            -1.1 * x0 + 0.8 * x1 + 0.2 * x2,
        )
        y = np.where(score < -0.45, 0, np.where(score < 0.45, 1, 2))
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "sklearn_digits_c4":
        bunch: Any = load_digits()
        pooled = bunch.images.reshape(len(bunch.target), 4, 2, 4, 2).mean(axis=(2, 4)).reshape(-1, 16)
        cols: dict[str, Any] = {f"p{i}": pooled[:, i].astype(np.float64) for i in range(16)}
        cols["group"] = np.where(bunch.target % 2 == 0, "A", "B").tolist()
        cols["target"] = (bunch.target >= 5).astype(int).tolist()
        df = pl.DataFrame(cols)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    raw_pq = ds_dir / "raw.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, ds_dir / "ingested", settings=settings)
    manifest = create_four_way_split(
        pq_path, settings, ds_dir / "splits", seed=seed, dataset_id=f"{dataset_name}_s{seed}"
    )
    return manifest, settings


def _load_tr_va(
    manifest: SplitManifest, overrides: dict[SplitName, Path] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pub = to_public_manifest(manifest)
    pub_ov = _public_overrides(overrides)
    if SplitName.TRAIN in pub_ov:
        tr = pl.read_parquet(pub_ov[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
    else:
        tr = (
            pl.scan_parquet(pub.parquet_path)
            .join(pl.scan_parquet(pub.train_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect()
            .to_pandas()
        )
    if SplitName.VALIDATION in pub_ov:
        va = pl.read_parquet(pub_ov[SplitName.VALIDATION]).sort(ROW_ID_COL).to_pandas()
    else:
        va = (
            pl.scan_parquet(pub.parquet_path)
            .join(pl.scan_parquet(pub.val_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect()
            .to_pandas()
        )
    return tr, va


def _fit_pipeline_adapter(
    train_df: pd.DataFrame, settings: DatasetSettings, model_family: str, seed: int
) -> SklearnAdapter:
    feat_cols = [c for c in train_df.columns if c not in {ROW_ID_COL, settings.target_column}]
    X_tr = train_df[feat_cols]
    y_tr = train_df[settings.target_column].to_numpy()
    num_cols = X_tr.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X_tr.columns if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    pre = ColumnTransformer(transformers=transformers, remainder="drop")

    if model_family == "logreg":
        est: Any = LogisticRegression(max_iter=400, random_state=seed)
    elif model_family == "random_forest":
        est = RandomForestClassifier(n_estimators=25, max_depth=8, random_state=seed, n_jobs=1)
    elif model_family == "hist_gbm":
        est = HistGradientBoostingClassifier(max_depth=4, max_iter=30, random_state=seed)
    elif model_family == "xgboost":
        est = xgb.XGBClassifier(
            n_estimators=25,
            max_depth=4,
            learning_rate=0.1,
            n_jobs=1,
            random_state=seed,
            eval_metric="logloss",
        )
    elif model_family == "lightgbm":
        est = lgb.LGBMClassifier(
            n_estimators=25,
            max_depth=4,
            learning_rate=0.1,
            n_jobs=1,
            random_state=seed,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unsupported model_family: {model_family}")

    pipe = Pipeline([("pre", pre), ("clf", est)])
    pipe.fit(X_tr, y_tr)
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    return SklearnAdapter(pipe, meta)


def _fit_blackbox_booster(
    train_df: pd.DataFrame, settings: DatasetSettings, seed: int, out_path: Path
) -> ModelAdapter:
    """Train numeric-only XGBClassifier and wrap its raw Booster as a BLACK_BOX adapter."""
    excluded = {ROW_ID_COL, settings.target_column, *settings.sensitive_columns}
    feat_cols = [c for c in train_df.columns if c not in excluded]
    X_tr = train_df[feat_cols]
    y_tr = train_df[settings.target_column].to_numpy()
    clf = xgb.XGBClassifier(
        n_estimators=25,
        max_depth=4,
        learning_rate=0.1,
        n_jobs=1,
        random_state=seed,
        eval_metric="logloss",
    )
    clf.fit(X_tr, y_tr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clf.get_booster().save_model(str(out_path))
    return build_xgboost_adapter(clf.get_booster(), out_path, "bb-hash")


def _boot_ci_mean(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    stats = vals[idx].mean(axis=1)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(lo), float(hi)


def _boot_ci_median(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    stats = np.median(vals[idx], axis=1)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Unit tests: registry, label invariance, ESS SKIPPED, weights routing, wrapper
# ---------------------------------------------------------------------------


def test_c4_registry_blackbox_only_label_invariance_ess_skip_and_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Weight function signature must NEVER accept labels
    sig_params = set(inspect.signature(compute_importance_weights).parameters.keys())
    assert not any(bad in sig_params for bad in ("y", "y_train", "y_val", "labels", "target"))

    manifest, settings = _build_c4_dataset("synth_binary_c4", seed=11, root_dir=tmp_path)
    inj = inject_data_shift(
        manifest, settings, severity=0.45, seed=11, out_dir=tmp_path / "inj_shift", scenario_id="c4_u"
    )
    pub_ov = _public_overrides(inj.split_parquet_overrides)
    tr_df, va_df = _load_tr_va(manifest, pub_ov)

    bb_adapter = _fit_blackbox_booster(tr_df, settings, seed=11, out_path=tmp_path / "bb.json")
    ref_adapter = _fit_pipeline_adapter(tr_df, settings, "logreg", seed=11)
    assert bb_adapter.capability_level == AdapterLevel.BLACK_BOX

    # Black-box adapters get ONLY black-box-compatible repairs from registry
    bb_shift_names = {r.name for r in DEFAULT_REGISTRY.for_failure_and_model(FailureType.DATA_SHIFT, bb_adapter)}
    bb_sg_names = {r.name for r in DEFAULT_REGISTRY.for_failure_and_model(FailureType.SUBGROUP_DROP, bb_adapter)}
    assert bb_shift_names == {"threshold_postprocess"}
    assert bb_sg_names == {"threshold_postprocess"}

    ref_shift_names = {r.name for r in DEFAULT_REGISTRY.for_failure_and_model(FailureType.DATA_SHIFT, ref_adapter)}
    assert {"importance_reweight", "threshold_postprocess"}.issubset(ref_shift_names)

    imp_rep = ImportanceReweightRepair()
    thr_rep = ThresholdPostProcessRepair()

    # Refittable repair fails safely when invoked directly on BLACK_BOX
    assert imp_rep.apply(bb_adapter, manifest, settings, split_parquet_overrides=pub_ov).status == RepairStatus.FAILED

    # Permuting VALIDATION labels yields identical importance weights and diagnostics
    feat_cols = ["x0", "x1", "x2", "group"]
    w_orig, diag_orig = compute_importance_weights(tr_df[feat_cols], va_df[feat_cols], clip_max=10.0, seed=11)

    va_perm_path = tmp_path / "val_permuted_labels.parquet"
    rng = np.random.default_rng(777)
    va_perm = va_df.copy()
    va_perm["target"] = rng.permutation(va_perm["target"].to_numpy())
    pl.from_pandas(va_perm).write_parquet(va_perm_path)

    w_perm, diag_perm = compute_importance_weights(tr_df[feat_cols], va_perm[feat_cols], clip_max=10.0, seed=11)
    assert np.allclose(w_orig, w_perm)
    assert diag_orig == diag_perm

    # Permuting VALIDATION labels does not change weights/diagnostics reported by ImportanceReweightRepair
    r_orig = imp_rep.apply(ref_adapter, manifest, settings, split_parquet_overrides=pub_ov, seed=11)
    r_perm = imp_rep.apply(
        ref_adapter,
        manifest,
        settings,
        split_parquet_overrides={SplitName.VALIDATION: va_perm_path},
        seed=11,
    )
    assert r_orig.status == RepairStatus.OK and r_perm.status == RepairStatus.OK
    assert r_orig.parameters["effective_sample_size"] == r_perm.parameters["effective_sample_size"]
    assert r_orig.parameters["fraction_clipped"] == r_perm.parameters["fraction_clipped"]

    # Same seed yields identical results for both C4 repairs
    r_same = imp_rep.apply(ref_adapter, manifest, settings, split_parquet_overrides=pub_ov, seed=11)
    assert r_orig.parameters == r_same.parameters
    assert r_orig.overall_val_metrics == r_same.overall_val_metrics
    assert r_orig.candidate_adapter is not None and r_same.candidate_adapter is not None
    assert np.allclose(
        r_orig.candidate_adapter.predict_proba(va_df[feat_cols]),
        r_same.candidate_adapter.predict_proba(va_df[feat_cols]),
    )

    t1 = thr_rep.apply(bb_adapter, manifest, settings, split_parquet_overrides=pub_ov, seed=11)
    t2 = thr_rep.apply(bb_adapter, manifest, settings, split_parquet_overrides=pub_ov, seed=11)
    assert t1.status == RepairStatus.OK and t2.status == RepairStatus.OK
    assert t1.parameters == t2.parameters
    assert t1.overall_val_metrics == t2.overall_val_metrics
    assert t1.candidate_adapter is not None and t2.candidate_adapter is not None
    bb_cols = bb_adapter.feature_names or ["x0", "x1", "x2"]
    assert np.allclose(
        t1.candidate_adapter.predict_proba(va_df[bb_cols]),
        t2.candidate_adapter.predict_proba(va_df[bb_cols]),
    )

    # Disjoint VALIDATION shift (no overlap) triggers SKIPPED with clear reason & diagnostics
    va_disjoint = va_df.copy()
    for col in ("x0", "x1", "x2"):
        va_disjoint[col] = va_disjoint[col] + 50.0
    disjoint_path = tmp_path / "val_disjoint.parquet"
    pl.from_pandas(va_disjoint).write_parquet(disjoint_path)
    skip_res = imp_rep.apply(
        ref_adapter,
        manifest,
        settings,
        parameters={"min_ess_fraction": 0.15},
        split_parquet_overrides={SplitName.VALIDATION: disjoint_path},
        seed=11,
    )
    assert skip_res.status == RepairStatus.SKIPPED
    assert skip_res.candidate_adapter is None
    assert "overlap" in skip_res.reason.lower()
    assert "effective_sample_size" in skip_res.parameters
    assert "fraction_clipped" in skip_res.parameters

    # Wrapper identity, probability validity, and untouched original adapter
    orig_bb_proba = bb_adapter.predict_proba(va_df[bb_cols]).copy()
    orig_bb_pred = bb_adapter.predict(va_df[bb_cols]).copy()
    id_wrapper = ThresholdAdjustedAdapter(bb_adapter)
    assert id_wrapper.capability_level == AdapterLevel.BLACK_BOX
    assert np.allclose(id_wrapper.predict_proba(va_df[bb_cols]), orig_bb_proba)
    assert np.array_equal(id_wrapper.predict(va_df[bb_cols]), orig_bb_pred)

    id_res = thr_rep.apply(
        bb_adapter, manifest, settings, parameters={"mode": "identity"}, split_parquet_overrides=pub_ov, seed=11
    )
    assert id_res.status == RepairStatus.OK and id_res.candidate_adapter is not None
    assert np.array_equal(id_res.candidate_adapter.predict(va_df[bb_cols]), orig_bb_pred)

    adj_wrapper = ThresholdAdjustedAdapter(bb_adapter, threshold=0.72)
    adj_proba = adj_wrapper.predict_proba(va_df[bb_cols])
    assert adj_proba.shape == orig_bb_proba.shape
    assert np.allclose(adj_proba.sum(axis=1), 1.0)
    assert np.array_equal(adj_wrapper.predict(va_df[bb_cols]), adj_wrapper.classes_[np.argmax(adj_proba, axis=1)])
    assert np.allclose(bb_adapter.predict_proba(va_df[bb_cols]), orig_bb_proba)

    # Sampler usage under tight memory cap + manifest hash + vault guard
    big_m, big_s = _build_c4_dataset("synth_binary_c4", seed=12, root_dir=tmp_path / "big")
    sampled_res = thr_rep.apply(bb_adapter, big_m, big_s, memory_limit_mb=50, seed=12)
    assert sampled_res.status == RepairStatus.OK

    data_dir = tmp_path / "vault_c4"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    assert (
        load_split_manifest(manifest.parquet_path.parent.parent / "splits" / "manifest.json").content_hash
        == manifest.content_hash
    )
    assert VaultAccess(ledger_path=data_dir / "vault_ledger.db").audit_log == []


@pytest.mark.parametrize("family", ["sklearn_pipe", "xgboost", "lightgbm", "catboost"])
def test_c4_importance_reweight_routes_sample_weight_across_families(
    tmp_path: Path, family: str
) -> None:
    manifest, settings = _build_c4_dataset("synth_binary_c4", seed=25, root_dir=tmp_path)
    inj = inject_data_shift(
        manifest, settings, severity=0.50, seed=25, out_dir=tmp_path / "inj", scenario_id="c4_fam"
    )
    pub_ov = _public_overrides(inj.split_parquet_overrides)
    tr_df, va_df = _load_tr_va(manifest, pub_ov)
    num_cols = ["x0", "x1", "x2"]

    adapter: ModelAdapter
    if family == "sklearn_pipe":
        adapter = _fit_pipeline_adapter(tr_df, settings, "logreg", seed=25)
        feat_cols = adapter.feature_names or num_cols
    elif family == "xgboost":
        clf = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=25, eval_metric="logloss")
        clf.fit(tr_df[num_cols], tr_df["target"].to_numpy())
        adapter = XGBoostClassifierAdapter(
            clf,
            ModelMetadata(
                model_family="xgboost",
                adapter_level=AdapterLevel.REFITTABLE,
                task_type=TaskType.CLASSIFICATION,
                feature_names=num_cols,
            ),
        )
        feat_cols = num_cols
    elif family == "lightgbm":
        clf = lgb.LGBMClassifier(n_estimators=25, max_depth=3, random_state=25, verbose=-1)
        clf.fit(tr_df[num_cols], tr_df["target"].to_numpy())
        adapter = LightGBMClassifierAdapter(
            clf,
            ModelMetadata(
                model_family="lightgbm",
                adapter_level=AdapterLevel.REFITTABLE,
                task_type=TaskType.CLASSIFICATION,
                feature_names=num_cols,
            ),
        )
        feat_cols = num_cols
    else:
        clf = CatBoostClassifier(iterations=30, depth=4, random_seed=25, verbose=0, allow_writing_files=False)
        clf.fit(tr_df[num_cols], tr_df["target"].to_numpy())
        adapter = CatBoostClassifierAdapter(
            clf,
            ModelMetadata(
                model_family="catboost",
                adapter_level=AdapterLevel.REFITTABLE,
                task_type=TaskType.CLASSIFICATION,
                feature_names=num_cols,
            ),
        )
        feat_cols = num_cols

    orig_before = adapter.predict_proba(va_df[feat_cols]).copy()
    res = ImportanceReweightRepair().apply(
        adapter,
        manifest,
        settings,
        parameters={"clip_max": 10.0},
        split_parquet_overrides=pub_ov,
        seed=25,
    )
    assert res.status == RepairStatus.OK, res.reason
    assert res.candidate_adapter is not None
    assert "effective_sample_size" in res.parameters
    assert "fraction_clipped" in res.parameters
    assert np.allclose(orig_before, adapter.predict_proba(va_df[feat_cols]))
    assert not np.allclose(orig_before, res.candidate_adapter.predict_proba(va_df[feat_cols]), atol=1e-5)

    if family == "sklearn_pipe":
        knn_pipe = Pipeline(
            [
                ("pre", ColumnTransformer([("num", StandardScaler(), num_cols)], remainder="drop")),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        )
        knn_pipe.fit(tr_df[num_cols], tr_df["target"].to_numpy())
        knn_ad = SklearnAdapter(
            knn_pipe,
            ModelMetadata(
                model_family="sklearn",
                adapter_level=AdapterLevel.REFITTABLE,
                task_type=TaskType.CLASSIFICATION,
                feature_names=num_cols,
            ),
        )
        fail_knn = ImportanceReweightRepair().apply(
            knn_ad, manifest, settings, split_parquet_overrides=pub_ov
        )
        assert fail_knn.status == RepairStatus.FAILED
        assert "sample_weight" in fail_knn.reason


def test_c4_fast_shift_and_blackbox_smoke(tmp_path: Path) -> None:
    manifest, settings = _build_c4_dataset("synth_multiclass_c4", seed=33, root_dir=tmp_path)
    inj = inject_data_shift(
        manifest, settings, severity=0.40, seed=33, out_dir=tmp_path / "inj_mc", scenario_id="c4_mc"
    )
    pub_ov = _public_overrides(inj.split_parquet_overrides)
    tr_df, va_df = _load_tr_va(manifest, pub_ov)
    ref_mc = _fit_pipeline_adapter(tr_df, settings, "logreg", seed=33)
    bb_mc = _fit_blackbox_booster(tr_df, settings, seed=33, out_path=tmp_path / "bb_mc.json")

    imp_res = ImportanceReweightRepair().apply(
        ref_mc, manifest, settings, parameters={"clip_max": 5.0}, split_parquet_overrides=pub_ov, seed=33
    )
    assert imp_res.status in {RepairStatus.OK, RepairStatus.SKIPPED}

    thr_res = ThresholdPostProcessRepair().apply(
        bb_mc, manifest, settings, split_parquet_overrides=pub_ov, seed=33
    )
    assert thr_res.status == RepairStatus.OK, thr_res.reason
    assert thr_res.candidate_adapter is not None
    assert "eval_half_delta_accuracy" in thr_res.overall_val_metrics
    assert "tune_half_delta_accuracy" in thr_res.overall_val_metrics
    bb_cols = bb_mc.feature_names or ["x0", "x1", "x2"]
    proba = thr_res.candidate_adapter.predict_proba(va_df[bb_cols])
    assert proba.shape == (len(va_df), 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# Empirical C4 study (@pytest.mark.slow): >=30 scenarios per case with CIs
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_c4_empirical_shift_importance_and_threshold_postprocess(tmp_path: Path) -> None:
    datasets = ("synth_binary_c4", "synth_multiclass_c4", "sklearn_digits_c4")
    model_families = ("logreg", "random_forest", "hist_gbm", "xgboost", "lightgbm")

    imp_rep = ImportanceReweightRepair()
    thr_rep = ThresholdPostProcessRepair()

    ds_cache: dict[tuple[str, int], tuple[SplitManifest, DatasetSettings]] = {}
    for ds_name in datasets:
        for seed in (701, 702, 703, 704, 705, 706, 707, 708, 709, 710):
            ds_cache[(ds_name, seed)] = _build_c4_dataset(ds_name, seed, tmp_path / "datasets")

    # 1) Injected data_shift at small (0.15), medium (0.40), large (0.70): 2 seeds x 3 ds x 5 models = 30 per level
    imp_records: list[dict[str, Any]] = []
    thr_shift_records: list[dict[str, Any]] = []

    for sev_label, sev in (("small", 0.15), ("medium", 0.40), ("large", 0.70)):
        for ds_name in datasets:
            for seed in (701, 702):
                manifest, settings = ds_cache[(ds_name, seed)]
                inj = inject_data_shift(
                    manifest,
                    settings,
                    severity=sev,
                    seed=seed,
                    out_dir=tmp_path / "inj" / f"shift_{sev_label}_{ds_name}_{seed}",
                    scenario_id=f"c4_{sev_label}_{ds_name}_{seed}",
                )
                pub_ov = _public_overrides(inj.split_parquet_overrides)
                tr_df, _ = _load_tr_va(manifest, pub_ov)

                # Also score BLACK_BOX booster once per (ds, seed) at medium shift (and extra seeds below)
                bb_ad = _fit_blackbox_booster(
                    tr_df, settings, seed, tmp_path / "bb" / f"{sev_label}_{ds_name}_{seed}.json"
                )
                if sev_label == "medium":
                    thr_bb = thr_rep.apply(bb_ad, manifest, settings, split_parquet_overrides=pub_ov, seed=seed, n_jobs=1)
                    assert thr_bb.status == RepairStatus.OK
                    thr_shift_records.append(
                        {
                            "adapter_kind": "black_box",
                            "delta_eval": thr_bb.overall_val_metrics["eval_half_delta_accuracy"],
                        }
                    )

                for mf in model_families:
                    adapter = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                    for clip_max in (5.0, 10.0, 20.0):
                        res = imp_rep.apply(
                            adapter,
                            manifest,
                            settings,
                            parameters={"clip_max": clip_max},
                            split_parquet_overrides=pub_ov,
                            seed=seed,
                            n_jobs=1,
                        )
                        assert res.status in {RepairStatus.OK, RepairStatus.SKIPPED}, res.reason
                        skipped = res.status == RepairStatus.SKIPPED
                        delta = 0.0 if skipped else float(res.overall_val_metrics["delta_accuracy"])
                        imp_records.append(
                            {
                                "sev_label": sev_label,
                                "severity": sev,
                                "dataset": ds_name,
                                "model_family": mf,
                                "seed": seed,
                                "clip_max": clip_max,
                                "skipped": skipped,
                                "delta_acc": delta,
                                "ess": float(res.parameters["effective_sample_size"]),
                                "ess_fraction": float(res.parameters["ess_fraction"]),
                                "frac_clipped": float(res.parameters["fraction_clipped"]),
                            }
                        )
                    if sev_label == "medium":
                        thr_ref = thr_rep.apply(
                            adapter, manifest, settings, split_parquet_overrides=pub_ov, seed=seed, n_jobs=1
                        )
                        assert thr_ref.status == RepairStatus.OK
                        thr_shift_records.append(
                            {
                                "adapter_kind": "refittable",
                                "delta_eval": thr_ref.overall_val_metrics["eval_half_delta_accuracy"],
                            }
                        )

    # Top up BLACK_BOX threshold shift scenarios to 30 total (already 6 above -> add 8 more seeds x 3 datasets = 24 -> 30)
    for ds_name in datasets:
        for seed in (703, 704, 705, 706, 707, 708, 709, 710):
            manifest, settings = ds_cache[(ds_name, seed)]
            inj = inject_data_shift(
                manifest,
                settings,
                severity=0.40,
                seed=seed,
                out_dir=tmp_path / "inj" / f"shift_bb_{ds_name}_{seed}",
                scenario_id=f"c4_bb_{ds_name}_{seed}",
            )
            pub_ov = _public_overrides(inj.split_parquet_overrides)
            tr_df, _ = _load_tr_va(manifest, pub_ov)
            bb_ad = _fit_blackbox_booster(tr_df, settings, seed, tmp_path / "bb" / f"s_{ds_name}_{seed}.json")
            thr_bb = thr_rep.apply(bb_ad, manifest, settings, split_parquet_overrides=pub_ov, seed=seed, n_jobs=1)
            assert thr_bb.status == RepairStatus.OK
            thr_shift_records.append(
                {
                    "adapter_kind": "black_box",
                    "delta_eval": thr_bb.overall_val_metrics["eval_half_delta_accuracy"],
                }
            )

    # 2) Threshold repair on subgroup_drop (underrepresented, realized gap > 0.05) and clean data (30 each per adapter kind)
    thr_sg_records: list[dict[str, Any]] = []
    for ds_name in datasets:
        for seed in (701, 702, 703, 704, 705, 706, 707, 708, 709, 710):
            manifest, settings = ds_cache[(ds_name, seed)]
            inj_sg = inject_subgroup_underrepresented(
                manifest,
                settings,
                severity=0.90,
                seed=seed,
                out_dir=tmp_path / "inj" / f"sg_c4_{ds_name}_{seed}",
                min_remaining=5,
            )
            pub_ov = _public_overrides(inj_sg.split_parquet_overrides)
            tr_df, va_df = _load_tr_va(manifest, pub_ov)
            sens_col = inj_sg.ground_truth.details["sensitive_column"]
            tg_val = inj_sg.ground_truth.details["affected_subgroup"]
            tg_key = f"{sens_col}={tg_val}"
            grp_mask = (va_df[sens_col] == tg_val).to_numpy()
            y_va = va_df[settings.target_column].to_numpy()

            # Black-box check on all 10 seeds x 3 datasets = 30 candidates (keep materialized)
            # Note: black-box booster excludes sensitive column, so check realized gap on refittable vs blackbox
            bb_ad = _fit_blackbox_booster(tr_df, settings, seed, tmp_path / "bb" / f"sg_{ds_name}_{seed}.json")
            bb_cols = bb_ad.feature_names or []
            bb_preds = bb_ad.classes_[np.argmax(bb_ad.predict_proba(va_df[bb_cols]), axis=1)]
            bb_gap = float(np.mean(y_va == bb_preds)) - float(np.mean(y_va[grp_mask] == bb_preds[grp_mask]))
            if bb_gap > 0.05:
                r_bb_sg = thr_rep.apply(
                    bb_ad, manifest, settings, target_group=tg_key, split_parquet_overrides=pub_ov, seed=seed, n_jobs=1
                )
                assert r_bb_sg.status == RepairStatus.OK
                thr_sg_records.append(
                    {
                        "adapter_kind": "black_box",
                        "delta_eval_target": r_bb_sg.target_val_metrics["delta_accuracy"],
                        "delta_eval_overall": r_bb_sg.overall_val_metrics["eval_half_delta_accuracy"],
                    }
                )

            if seed in (701, 702, 703):
                for mf in model_families:
                    ref_ad = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                    ref_cols = ref_ad.feature_names or []
                    ref_preds = ref_ad.classes_[np.argmax(ref_ad.predict_proba(va_df[ref_cols]), axis=1)]
                    ref_gap = float(np.mean(y_va == ref_preds)) - float(np.mean(y_va[grp_mask] == ref_preds[grp_mask]))
                    if ref_gap > 0.05:
                        r_ref_sg = thr_rep.apply(
                            ref_ad, manifest, settings, target_group=tg_key, split_parquet_overrides=pub_ov, seed=seed, n_jobs=1
                        )
                        assert r_ref_sg.status == RepairStatus.OK
                        thr_sg_records.append(
                            {
                                "adapter_kind": "refittable",
                                "delta_eval_target": r_ref_sg.target_val_metrics["delta_accuracy"],
                                "delta_eval_overall": r_ref_sg.overall_val_metrics["eval_half_delta_accuracy"],
                            }
                        )

    # Clean data for ThresholdPostProcessRepair (30 refittable + 30 black_box)
    thr_clean_records: list[dict[str, Any]] = []
    for ds_name in datasets:
        for seed in (701, 702, 703, 704, 705, 706, 707, 708, 709, 710):
            manifest, settings = ds_cache[(ds_name, seed)]
            tr_df, _ = _load_tr_va(manifest)
            bb_ad = _fit_blackbox_booster(tr_df, settings, seed, tmp_path / "bb" / f"cl_{ds_name}_{seed}.json")
            r_bb_cl = thr_rep.apply(bb_ad, manifest, settings, seed=seed, n_jobs=1)
            assert r_bb_cl.status == RepairStatus.OK
            thr_clean_records.append(
                {
                    "adapter_kind": "black_box",
                    "delta_eval": r_bb_cl.overall_val_metrics["eval_half_delta_accuracy"],
                }
            )
            if seed in (701, 702):
                for mf in model_families:
                    ref_ad = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                    r_ref_cl = thr_rep.apply(ref_ad, manifest, settings, seed=seed, n_jobs=1)
                    assert r_ref_cl.status == RepairStatus.OK
                    thr_clean_records.append(
                        {
                            "adapter_kind": "refittable",
                            "delta_eval": r_ref_cl.overall_val_metrics["eval_half_delta_accuracy"],
                        }
                    )

    imp_df = pd.DataFrame(imp_records)
    lines = ["\n=== Group C4 Empirical Report ===", "\n[1] ImportanceReweightRepair across data_shift severities (n=30 per severity x clip)"]
    for sev_label in ("small", "medium", "large"):
        sub_s = imp_df[imp_df["sev_label"] == sev_label]
        lines.append(f"  Severity {sev_label} ({sub_s['severity'].iloc[0]:.2f}):")
        for clip_max in (5.0, 10.0, 20.0):
            grp = sub_s[sub_s["clip_max"] == clip_max]
            assert len(grp) == 30
            d = grp["delta_acc"].to_numpy(dtype=np.float64)
            imp = (d > 0.0).astype(np.float64)
            sk = grp["skipped"].to_numpy(dtype=np.float64)
            lines.append(
                f"    clip={clip_max:.0f} (n=30): win={int(imp.sum())}/30 ({np.mean(imp):.1%} [{_boot_ci_mean(imp, seed=42)[0]:.1%}, {_boot_ci_mean(imp, seed=42)[1]:.1%}]) | "
                f"mean={np.mean(d):+.4f} [{_boot_ci_mean(d, seed=43)[0]:+.4f}, {_boot_ci_mean(d, seed=43)[1]:+.4f}] | "
                f"median={np.median(d):+.4f} [{_boot_ci_median(d, seed=44)[0]:+.4f}, {_boot_ci_median(d, seed=44)[1]:+.4f}] | "
                f"ESS={grp['ess'].mean():.1f} ({grp['ess_fraction'].mean():.1%}) | "
                f"clipped={grp['frac_clipped'].mean():.1%} | skip_rate={np.mean(sk):.1%}"
            )
        best_s = sub_s.groupby(["dataset", "model_family", "seed"])["delta_acc"].max()
        dn_s = int((best_s < 0.01).sum())
        lines.append(f"    do_nothing_best (no clip >= +0.01): {dn_s}/{len(best_s)} ({dn_s / len(best_s):.1%})")

    lines.append("\n[2] ThresholdPostProcessRepair (held-out eval half)")
    thr_shift_df = pd.DataFrame(thr_shift_records)
    thr_sg_df = pd.DataFrame(thr_sg_records)
    thr_clean_df = pd.DataFrame(thr_clean_records)

    for case_name, df_case, col_name in (
        ("data_shift (sev=0.40)", thr_shift_df, "delta_eval"),
        ("clean data", thr_clean_df, "delta_eval"),
    ):
        lines.append(f"  Case: {case_name}")
        for kind in ("black_box", "refittable"):
            grp = df_case[df_case["adapter_kind"] == kind]
            assert len(grp) >= 30, f"{case_name} {kind}: {len(grp)} < 30"
            d = grp[col_name].to_numpy(dtype=np.float64)
            imp = (d > 0.0).astype(np.float64)
            lines.append(
                f"    {kind} (n={len(grp)}): win={int(imp.sum())}/{len(grp)} "
                f"({np.mean(imp):.1%} [{_boot_ci_mean(imp, seed=42)[0]:.1%}, {_boot_ci_mean(imp, seed=42)[1]:.1%}]) | "
                f"mean_eval_delta={np.mean(d):+.4f} [{_boot_ci_mean(d, seed=43)[0]:+.4f}, {_boot_ci_mean(d, seed=43)[1]:+.4f}]"
            )

    lines.append("  Case: subgroup_drop (realized gap > 0.05)")
    for kind in ("black_box", "refittable"):
        grp = thr_sg_df[thr_sg_df["adapter_kind"] == kind]
        if len(grp) == 0:
            lines.append(f"    {kind} (n=0): 0 materialized scenarios")
            continue
        dt = grp["delta_eval_target"].to_numpy(dtype=np.float64)
        do = grp["delta_eval_overall"].to_numpy(dtype=np.float64)
        imp = (dt > 0.0).astype(np.float64)
        lines.append(
            f"    {kind} (n={len(grp)}): target_win={int(imp.sum())}/{len(grp)} "
            f"({np.mean(imp):.1%} [{_boot_ci_mean(imp, seed=42)[0]:.1%}, {_boot_ci_mean(imp, seed=42)[1]:.1%}]) | "
            f"mean_eval_target={np.mean(dt):+.4f} [{_boot_ci_mean(dt, seed=43)[0]:+.4f}, {_boot_ci_mean(dt, seed=43)[1]:+.4f}] | "
            f"mean_eval_overall={np.mean(do):+.4f} [{_boot_ci_mean(do, seed=44)[0]:+.4f}, {_boot_ci_mean(do, seed=44)[1]:+.4f}]"
        )

    assert len(thr_sg_df[thr_sg_df["adapter_kind"] == "refittable"]) >= 30
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# C4b: Materialized shift helper, data_shift_tilt, & detector evaluation
# ---------------------------------------------------------------------------


def _build_c4b_dataset(
    dataset_name: str,
    seed: int,
    root_dir: Path,
) -> tuple[SplitManifest, DatasetSettings]:
    ds_dir = root_dir / f"{dataset_name}_s{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if dataset_name == "synth_binary_c4b":
        n_rows = 1600
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        score = x0 + 0.8 * x1 + 0.4 * x2
        y = (score > 0.0).astype(int)
        flip_tail = (np.abs(x0) > 1.0) | (np.abs(x1) > 1.0) | (np.abs(x2) > 1.0)
        tail_noise = rng.random(n_rows) < np.where(flip_tail, 0.35, 0.02)
        y = np.where(tail_noise, 1 - y, y)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "synth_multiclass_c4b":
        n_rows = 3000
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        score = x0 + 0.8 * x1 + 0.4 * x2
        y = np.where(score < -0.5, 0, np.where(score < 0.5, 1, 2))
        flip_tail = (np.abs(x0) > 1.0) | (np.abs(x1) > 1.0) | (np.abs(x2) > 1.0)
        tail_noise = rng.random(n_rows) < np.where(flip_tail, 0.38, 0.02)
        y = np.where(tail_noise, (y + 1) % 3, y)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "sklearn_digits_c4b":
        bunch: Any = load_digits()
        pooled = bunch.images.reshape(len(bunch.target), 4, 2, 4, 2).mean(axis=(2, 4)).reshape(-1, 16)
        cols: dict[str, Any] = {f"p{i}": pooled[:, i].astype(np.float64) for i in range(16)}
        cols["group"] = np.where(bunch.target % 2 == 0, "A", "B").tolist()
        cols["target"] = (bunch.target >= 5).astype(int).tolist()
        df = pl.DataFrame(cols)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    raw_pq = ds_dir / "raw.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, ds_dir / "ingested", settings=settings)
    manifest = create_four_way_split(
        pq_path, settings, ds_dir / "splits", seed=seed, dataset_id=f"{dataset_name}_s{seed}"
    )
    return manifest, settings


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def test_c4b_fast_materialized_shift_and_tilt_smoke(tmp_path: Path) -> None:
    manifest, settings = _build_c4b_dataset("synth_binary_c4b", seed=801, root_dir=tmp_path)
    tr_df, _ = _load_tr_va(manifest)
    adapter = _fit_pipeline_adapter(tr_df, settings, "logreg", seed=801)

    # Clean validation against itself has drop == 0.0 and materialized == False
    pub = to_public_manifest(manifest)
    clean_val = pl.scan_parquet(pub.parquet_path).join(
        pl.scan_parquet(pub.val_idx_path), on=ROW_ID_COL, how="inner"
    ).collect()
    clean_val_copy = tmp_path / "clean_val_copy.parquet"
    clean_val.write_parquet(clean_val_copy)
    mat_clean, acc_c1, acc_c2, drop_clean = measure_shift_accuracy_drop(
        adapter, manifest, settings, clean_val_copy, min_drop=0.03
    )
    assert mat_clean is False
    assert abs(drop_clean) <= 1e-6
    assert abs(acc_c1 - acc_c2) <= 1e-6

    inj_tilt = inject_data_shift_tilt(
        manifest,
        settings,
        severity=0.60,
        seed=801,
        out_dir=tmp_path / "inj_tilt",
        scenario_id="c4b_fast_tilt",
        feature="x0",
        beta=2.2,
    )
    pub_ov = _public_overrides(inj_tilt.split_parquet_overrides)
    mat_t, clean_a, shift_a, drop_a = measure_shift_accuracy_drop(
        adapter, manifest, settings, pub_ov[SplitName.VALIDATION], min_drop=0.03
    )
    assert abs((clean_a - shift_a) - drop_a) <= 1e-4

    shift_res = inspect_data_shift(
        manifest, settings, split_parquet_overrides=pub_ov, seed=801, n_jobs=1
    )
    assert shift_res.domain_auc > 0.5
    assert "x0" in shift_res.feature_reports

    r_imp = ImportanceReweightRepair().apply(
        adapter, manifest, settings, split_parquet_overrides=pub_ov, seed=801, n_jobs=1
    )
    assert r_imp.status in {RepairStatus.OK, RepairStatus.SKIPPED}
    r_thr = ThresholdPostProcessRepair().apply(
        adapter, manifest, settings, split_parquet_overrides=pub_ov, seed=801, n_jobs=1
    )
    assert r_thr.status == RepairStatus.OK


@pytest.mark.slow
def test_c4b_fair_evaluation_mean_scale_vs_tilt(tmp_path: Path) -> None:
    from modelmedic.data.settings_loader import AppSettings

    datasets = ("synth_binary_c4b", "synth_multiclass_c4b", "sklearn_digits_c4b")
    model_families = ("logreg", "random_forest", "hist_gbm", "xgboost", "lightgbm")
    c4b_app = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data",
        memory_limit_mb=512,
        mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
        repair_threshold_min_val_rows=50,
    )

    imp_rep = ImportanceReweightRepair()
    thr_rep = ThresholdPostProcessRepair()

    # Use enough seeds per mode/severity so every case reaches >=30 materialized scenarios
    mode_specs: tuple[
        tuple[Literal["mean_scale", "data_shift_tilt"], str, float, tuple[int, ...]], ...
    ] = (
        ("mean_scale", "small", 0.25, tuple(range(801, 807))),
        ("mean_scale", "medium", 0.45, tuple(range(801, 807))),
        ("mean_scale", "large", 0.75, tuple(range(801, 807))),
        ("data_shift_tilt", "small", 0.30, tuple(range(801, 840))),
        ("data_shift_tilt", "medium", 0.50, tuple(range(801, 825))),
        ("data_shift_tilt", "large", 0.80, tuple(range(801, 820))),
    )

    ds_cache: dict[tuple[str, int], tuple[SplitManifest, DatasetSettings, dict[str, SklearnAdapter]]] = {}

    def _get_cached(ds_name: str, seed: int) -> tuple[SplitManifest, DatasetSettings, dict[str, SklearnAdapter]]:
        key = (ds_name, seed)
        if key not in ds_cache:
            m, s = _build_c4b_dataset(ds_name, seed, tmp_path / "datasets")
            tr_df, _ = _load_tr_va(m)
            adapters: dict[str, SklearnAdapter] = {
                mf: _fit_pipeline_adapter(tr_df, s, mf, seed) for mf in model_families
            }
            ds_cache[key] = (m, s, adapters)
        return ds_cache[key]

    mat_counts: list[dict[str, Any]] = []
    imp_records: list[dict[str, Any]] = []
    thr_records: list[dict[str, Any]] = []
    tilt_detector_cells: list[tuple[SplitManifest, DatasetSettings, Path, str, float, int]] = []
    seen_tilt_keys: set[tuple[str, str, int]] = set()

    for mode, sev_label, sev, seeds in mode_specs:
        mat_in_case = 0
        for seed in seeds:
            # Stop evaluating extra seeds once we already have >=32 materialized scenarios (min 5 seeds tried)
            if mat_in_case >= 32 and seed - seeds[0] >= 5:
                break
            for ds_name in datasets:
                manifest, settings, adapters = _get_cached(ds_name, seed)
                inj = inject_data_shift(
                    manifest,
                    settings,
                    severity=sev,
                    seed=seed,
                    out_dir=tmp_path / "inj" / f"{mode}_{sev_label}_{ds_name}_{seed}",
                    scenario_id=f"c4b_{mode}_{sev_label}_{ds_name}_{seed}",
                    mode=mode,
                )
                pub_ov = _public_overrides(inj.split_parquet_overrides)
                shifted_val_path = pub_ov[SplitName.VALIDATION]

                for mf in model_families:
                    ad = adapters[mf]
                    materialized, _, _, drop = measure_shift_accuracy_drop(
                        ad, manifest, settings, shifted_val_path, min_drop=0.03
                    )
                    mat_counts.append(
                        {
                            "mode": mode,
                            "sev_label": sev_label,
                            "severity": sev,
                            "dataset": ds_name,
                            "model_family": mf,
                            "seed": seed,
                            "materialized": materialized,
                            "drop": drop,
                        }
                    )
                    if not materialized:
                        continue
                    mat_in_case += 1

                    if mode == "data_shift_tilt":
                        tkey = (sev_label, ds_name, seed)
                        if tkey not in seen_tilt_keys:
                            seen_tilt_keys.add(tkey)
                            tilt_detector_cells.append(
                                (
                                    manifest,
                                    settings,
                                    shifted_val_path,
                                    str(inj.ground_truth.details["feature"]),
                                    sev,
                                    seed,
                                )
                            )

                    best_any_delta = -1.0
                    for clip_max in (5.0, 10.0, 20.0):
                        res = imp_rep.apply(
                            ad,
                            manifest,
                            settings,
                            parameters={"clip_max": clip_max},
                            split_parquet_overrides=pub_ov,
                            seed=seed,
                            n_jobs=1,
                        )
                        assert res.status in {RepairStatus.OK, RepairStatus.SKIPPED}, res.reason
                        skipped = res.status == RepairStatus.SKIPPED
                        delta = 0.0 if skipped else float(res.overall_val_metrics["delta_accuracy"])
                        best_any_delta = max(best_any_delta, delta)
                        imp_records.append(
                            {
                                "mode": mode,
                                "sev_label": sev_label,
                                "severity": sev,
                                "dataset": ds_name,
                                "model_family": mf,
                                "seed": seed,
                                "clip_max": clip_max,
                                "skipped": skipped,
                                "delta_acc": delta,
                                "ess": float(res.parameters["effective_sample_size"]),
                                "ess_fraction": float(res.parameters["ess_fraction"]),
                                "frac_clipped": float(res.parameters["fraction_clipped"]),
                            }
                        )

                    thr_res = thr_rep.apply(
                        ad,
                        manifest,
                        settings,
                        app_settings=c4b_app,
                        split_parquet_overrides=pub_ov,
                        seed=seed,
                        n_jobs=1,
                    )
                    assert thr_res.status == RepairStatus.OK, thr_res.reason
                    thr_delta = float(thr_res.overall_val_metrics["eval_half_delta_accuracy"])
                    best_any_delta = max(best_any_delta, thr_delta)
                    thr_records.append(
                        {
                            "mode": mode,
                            "sev_label": sev_label,
                            "severity": sev,
                            "dataset": ds_name,
                            "model_family": mf,
                            "seed": seed,
                            "delta_eval": thr_delta,
                            "best_overall_delta": best_any_delta,
                        }
                    )

    mat_df = pd.DataFrame(mat_counts)
    imp_df = pd.DataFrame(imp_records)
    thr_df = pd.DataFrame(thr_records)

    lines = ["\n=== C4b Materialized Shift Evaluation Report (baseline drop >= 0.03) ==="]
    lines.append("\n[1] Materialization rates per mode, severity, and model family:")
    for mode in ("mean_scale", "data_shift_tilt"):
        lines.append(f"  Mode: {mode}")
        sub_m = mat_df[mat_df["mode"] == mode]
        for sev_label in ("small", "medium", "large"):
            sub_s = sub_m[sub_m["sev_label"] == sev_label]
            n_mat = int(sub_s["materialized"].sum())
            n_tot = len(sub_s)
            assert n_mat >= 30, f"{mode} {sev_label}: only {n_mat}/{n_tot} materialized (<30)"
            per_mf = ", ".join(
                f"{mf}:{int(sub_s[sub_s['model_family'] == mf]['materialized'].sum())}/{len(sub_s[sub_s['model_family'] == mf])}"
                for mf in model_families
            )
            lines.append(
                f"    {sev_label} (sev={sub_s['severity'].iloc[0]:.2f}): {n_mat}/{n_tot} "
                f"({n_mat / n_tot:.1%}) | by family: {per_mf}"
            )

    lines.append("\n[2] Repair performance on materialized scenarios (95% bootstrap CIs):")
    for mode in ("mean_scale", "data_shift_tilt"):
        lines.append(f"  Mode: {mode}")
        for sev_label in ("small", "medium", "large"):
            sub_imp = imp_df[(imp_df["mode"] == mode) & (imp_df["sev_label"] == sev_label)]
            sub_thr = thr_df[(thr_df["mode"] == mode) & (thr_df["sev_label"] == sev_label)]
            n_sc = len(sub_thr)
            lines.append(f"    Severity {sev_label} (materialized n={n_sc}):")
            for clip_max in (5.0, 10.0, 20.0):
                grp = sub_imp[sub_imp["clip_max"] == clip_max]
                d = grp["delta_acc"].to_numpy(dtype=np.float64)
                win = (d > 0.0).astype(np.float64)
                sk = grp["skipped"].to_numpy(dtype=np.float64)
                lines.append(
                    f"      imp_reweight clip={clip_max:.0f}: win={int(win.sum())}/{n_sc} "
                    f"({np.mean(win):.1%} [{_boot_ci_mean(win, seed=42)[0]:.1%}, {_boot_ci_mean(win, seed=42)[1]:.1%}]) | "
                    f"mean={np.mean(d):+.4f} [{_boot_ci_mean(d, seed=43)[0]:+.4f}, {_boot_ci_mean(d, seed=43)[1]:+.4f}] | "
                    f"median={np.median(d):+.4f} [{_boot_ci_median(d, seed=44)[0]:+.4f}, {_boot_ci_median(d, seed=44)[1]:+.4f}] | "
                    f"ESS={grp['ess'].mean():.1f} ({grp['ess_fraction'].mean():.1%}) | "
                    f"skip={np.mean(sk):.1%}"
                )
            dt = sub_thr["delta_eval"].to_numpy(dtype=np.float64)
            tw = (dt > 0.0).astype(np.float64)
            lines.append(
                f"      threshold_postprocess: win={int(tw.sum())}/{n_sc} "
                f"({np.mean(tw):.1%} [{_boot_ci_mean(tw, seed=45)[0]:.1%}, {_boot_ci_mean(tw, seed=45)[1]:.1%}]) | "
                f"mean_eval={np.mean(dt):+.4f} [{_boot_ci_mean(dt, seed=46)[0]:+.4f}, {_boot_ci_mean(dt, seed=46)[1]:+.4f}] | "
                f"median_eval={np.median(dt):+.4f} [{_boot_ci_median(dt, seed=47)[0]:+.4f}, {_boot_ci_median(dt, seed=47)[1]:+.4f}]"
            )
            dn_imp = int((sub_imp.groupby(["dataset", "model_family", "seed"])["delta_acc"].max() < 0.01).sum())
            dn_any = int((sub_thr["best_overall_delta"] < 0.01).sum())
            lines.append(
                f"      do_nothing_best (< +0.01): all_repairs={dn_any}/{n_sc} ({dn_any / n_sc:.1%}) | "
                f"imp_reweight_only={dn_imp}/{n_sc} ({dn_imp / n_sc:.1%})"
            )

    # 3) Shift detector on tilt scenarios & matching-size clean scenarios (at least 30 each)
    det_tilt_rows: list[dict[str, Any]] = []
    det_clean_rows: list[dict[str, Any]] = []
    # Top up tilt_detector_cells to at least 30 unique (ds, seed, sev) tilt checks if < 30
    if len(tilt_detector_cells) < 30:
        for ds_name in datasets:
            for seed in range(801, 813):
                if len(tilt_detector_cells) >= 30:
                    break
                if ("medium", ds_name, seed) in seen_tilt_keys:
                    continue
                seen_tilt_keys.add(("medium", ds_name, seed))
                m, s, _ = _get_cached(ds_name, seed)
                inj = inject_data_shift_tilt(
                    m, s, severity=0.50, seed=seed, out_dir=tmp_path / "det_tilt" / f"{ds_name}_{seed}",
                    scenario_id=f"det_tilt_{ds_name}_{seed}",
                )
                tilt_detector_cells.append(
                    (
                        m,
                        s,
                        inj.split_parquet_overrides[SplitName.VALIDATION],
                        str(inj.ground_truth.details["feature"]),
                        0.50,
                        seed,
                    )
                )

    for idx_cell, (manifest, settings, tilt_val_path, true_feat, _, seed) in enumerate(tilt_detector_cells[:45]):
        res_t = inspect_data_shift(
            manifest,
            settings,
            split_parquet_overrides={SplitName.VALIDATION: tilt_val_path},
            seed=seed,
            n_jobs=1,
        )
        flagged_t = res_t.finding is not None
        det_feats = set(res_t.shifted_features)
        prec = (1.0 / len(det_feats)) if (true_feat in det_feats and det_feats) else 0.0
        rec = 1.0 if true_feat in det_feats else 0.0
        det_tilt_rows.append(
            {
                "category": "tilt_detection",
                "seed": int(seed),
                "flagged": flagged_t,
                "precision": prec,
                "recall": rec,
                "domain_auc": res_t.domain_auc,
            }
        )

        # Clean same-size check (uniform subsample of clean VALIDATION matching tilt_val_path height)
        n_kept = pl.scan_parquet(tilt_val_path).select(pl.len()).collect().item()
        pub = to_public_manifest(manifest)
        clean_val_pl = (
            pl.scan_parquet(pub.parquet_path)
            .join(pl.scan_parquet(pub.val_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect()
        )
        sample_clean = clean_val_pl.sample(n=min(int(n_kept), clean_val_pl.height), seed=seed + 9000 + idx_cell)
        clean_ov_path = tmp_path / "det_clean" / f"clean_ss_{idx_cell}.parquet"
        clean_ov_path.parent.mkdir(parents=True, exist_ok=True)
        sample_clean.write_parquet(clean_ov_path)
        res_c = inspect_data_shift(
            manifest,
            settings,
            split_parquet_overrides={SplitName.VALIDATION: clean_ov_path},
            seed=seed,
            n_jobs=1,
        )
        det_clean_rows.append({
            "category": "same_size_clean_fp",
            "seed": int(seed),
            "flagged": res_c.finding is not None,
            "n_val": int(n_kept),
        })

    dt_df = pd.DataFrame(det_tilt_rows)
    dc_df = pd.DataFrame(det_clean_rows)
    n_det = len(dt_df)
    n_det_flag = int(dt_df["flagged"].sum())
    det_w = _wilson_ci(n_det_flag, n_det)
    n_cl = len(dc_df)
    n_cl_flag = int(dc_df["flagged"].sum())
    cl_w = _wilson_ci(n_cl_flag, n_cl)

    flagged_only = dt_df[dt_df["flagged"]]
    prec_flagged = float(flagged_only["precision"].mean()) if len(flagged_only) > 0 else 0.0
    rec_flagged = float(flagged_only["recall"].mean()) if len(flagged_only) > 0 else 0.0
    lines.append("\n[3] Shift detector on data_shift_tilt vs same-size clean VALIDATION:")
    lines.append(
        f"  Tilt detection rate: {n_det_flag}/{n_det} ({n_det_flag / n_det:.1%}, Wilson [{det_w[0]:.1%}, {det_w[1]:.1%}]) | "
        f"mean domain_auc={dt_df['domain_auc'].mean():.3f}"
    )
    lines.append(
        f"  Feature localization (all tilt n={n_det}): precision={dt_df['precision'].mean():.1%}, recall={dt_df['recall'].mean():.1%} | "
        f"(among flagged n={n_det_flag}): precision={prec_flagged:.1%}, recall={rec_flagged:.1%}"
    )
    lines.append(
        f"  Same-size clean false-positive rate (n={n_cl}, median val size={int(dc_df['n_val'].median())}): "
        f"{n_cl_flag}/{n_cl} ({n_cl_flag / n_cl:.1%}, Wilson [{cl_w[0]:.1%}, {cl_w[1]:.1%}])"
    )
    print("\n".join(lines))

    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact

    write_calibration_artifact(
        "d1_shift_c4b_tilt_power_fp",
        categories={
            "tilt_detection": {
                "count": int(n_det_flag),
                "total": int(n_det),
                "rate": round(float(n_det_flag / n_det), 6) if n_det else 0.0,
            },
            "same_size_clean_fp": {
                "count": int(n_cl_flag),
                "total": int(n_cl),
                "rate": round(float(n_cl_flag / n_cl), 6) if n_cl else 0.0,
            },
        },
        trials=[*det_tilt_rows, *det_clean_rows],
        settings={
            "detector_shift_psi_threshold": 0.20,
            "detector_shift_auc_threshold": 0.65,
            "detector_shift_alpha": 0.05,
            "verifier_bootstrap_resamples": 200,
        },
    )


def test_f2_threshold_adapter_class_mapping_consistency_and_min_val_rows(tmp_path: Path) -> None:
    """Verify ThresholdAdjustedAdapter class/column/argmax consistency and min-val-row SKIPPED guard."""
    from modelmedic.data.settings_loader import AppSettings
    from modelmedic.data.splits import load_split_lazy
    from modelmedic.repairs.runner import execute_repair
    from modelmedic.types import RepairAction
    from modelmedic.verifier.evaluator import verify_repair

    def _fit_lr(manifest: SplitManifest, settings: DatasetSettings, seed: int) -> SklearnAdapter:
        tr = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
        feat_cols = ["x0", "x1", "x2", "group"]
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), ["x0", "x1", "x2"]),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
            ]
        )
        pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=300, random_state=seed))])
        pipe.fit(tr[feat_cols], tr[settings.target_column].to_numpy())
        return SklearnAdapter(
            pipe,
            metadata=ModelMetadata(
                model_family="sklearn",
                adapter_level=AdapterLevel.REFITTABLE,
                task_type=TaskType.CLASSIFICATION,
                feature_names=feat_cols,
            ),
        )

    # 1. Small dataset (< 100 binary val rows) -> threshold_postprocess returns SKIPPED with reason
    rng = np.random.default_rng(101)
    n_small = 400
    df_small = pl.DataFrame(
        {
            "x0": rng.normal(size=n_small),
            "x1": rng.normal(size=n_small),
            "x2": rng.normal(size=n_small),
            "group": rng.choice(["A", "B"], size=n_small, p=[0.65, 0.35]),
            "target": rng.integers(0, 2, size=n_small),
        }
    )
    sm_pq = tmp_path / "small_thr" / "raw.parquet"
    sm_pq.parent.mkdir(parents=True, exist_ok=True)
    df_small.write_parquet(sm_pq)
    settings_small = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
        positive_label=1,
    )
    ing_small_pq, _ = ingest_to_parquet(sm_pq, tmp_path / "small_thr" / "ingested", settings_small)
    manifest_small = create_four_way_split(ing_small_pq, settings_small, tmp_path / "small_thr" / "splits", seed=101)
    adapter_small = _fit_lr(manifest_small, settings_small, seed=101)
    app_small = AppSettings(
        data_dir=tmp_path / "app_small",
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns_small').as_posix()}",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
        repair_isolation="inproc",
    )
    res_skip = execute_repair(
        RepairAction(
            repair_name="threshold_postprocess",
            target_failure=FailureType.DATA_SHIFT,
            required_model_level=AdapterLevel.BLACK_BOX,
        ),
        adapter_small,
        manifest_small,
        settings_small,
        app_settings=app_small,
        run_id=10101,
        seed=101,
    )
    assert res_skip.status == RepairStatus.SKIPPED
    assert "Insufficient validation rows" in res_skip.reason

    # 2. Consistency of class order, column order, argmax rule & identity across VAL, TEST, and Verifier
    manifest_ok, settings_ok = _build_c4_dataset("synth_multiclass_c4", seed=102, root_dir=tmp_path / "ok_thr")
    adapter_ok = _fit_lr(manifest_ok, settings_ok, seed=102)
    val_df = load_split_lazy(manifest_ok, SplitName.VALIDATION).sort(ROW_ID_COL).collect().to_pandas()
    test_df = load_split_lazy(manifest_ok, SplitName.TEST).sort(ROW_ID_COL).collect().to_pandas()
    feat_cols = ["x0", "x1", "x2", "group"]

    id_wrap = ThresholdAdjustedAdapter(adapter_ok)
    assert np.array_equal(id_wrap.classes_, adapter_ok.classes_)
    for split_df in (val_df, test_df):
        X = split_df[feat_cols]
        assert np.allclose(id_wrap.predict_proba(X), adapter_ok.predict_proba(X))
        assert np.array_equal(id_wrap.predict(X), adapter_ok.predict(X))

    mult_wrap = ThresholdAdjustedAdapter(adapter_ok, multipliers=[1.4, 0.8, 1.0])
    assert np.array_equal(mult_wrap.classes_, adapter_ok.classes_)
    for split_df in (val_df, test_df):
        X = split_df[feat_cols]
        proba = mult_wrap.predict_proba(X)
        assert proba.shape == (len(X), len(adapter_ok.classes_))
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert np.array_equal(mult_wrap.predict(X), adapter_ok.classes_[np.argmax(proba, axis=1)])

    # Verify identity wrapper inside verify_repair produces exact 0.0 gain and 0.0 harm on VAULT
    app_ok = AppSettings(
        data_dir=tmp_path / "app_ok",
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns_ok').as_posix()}",
        DATABASE_URL="mysql+pymysql://u:p@localhost:3306/modelmedic",
        repair_isolation="inproc",
        verifier_bootstrap_resamples=30,
    )
    ver_id = verify_repair(
        adapter_ok,
        id_wrap,
        manifest_ok,
        settings_ok,
        run_id="f2_id_verify",
        vault_access=VaultAccess(ledger_path=tmp_path / "ledger_f2.db"),
        app_settings=app_ok,
    )
    assert ver_id.accepted is False
    assert ver_id.targeted_gain == 0.0
    assert ver_id.harm_elsewhere == 0.0
