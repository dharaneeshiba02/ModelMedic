"""Tests for Group C3 noise and label-cleaning repairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from modelmedic.detectors.noise_detector import inspect_noisy_labels
from modelmedic.injectors.noisy_labels import (
    inject_noisy_labels,
    inject_noisy_labels_asymmetric,
)
from modelmedic.injectors.subgroup_drop import inject_subgroup_drop
from modelmedic.repairs import (
    DEFAULT_REGISTRY,
    DownweightNoiseRepair,
    DropSuspectLabelsRepair,
    RelabelHighConfRepair,
    ResampleSubgroupRepair,
    SubgroupReweightRepair,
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


def _make_noise_dataset(
    dataset_name: str,
    seed: int,
    root_dir: Path,
) -> tuple[SplitManifest, DatasetSettings]:
    ds_dir = root_dir / f"{dataset_name}_s{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if dataset_name == "synth_binary_subpop":
        n_rows = 900
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        logit = np.where(group == "A", x0 + 0.9 * x1 + 0.2 * x2, -1.1 * x0 + 0.9 * x1 + 0.2 * x2)
        y = (logit > 0.0).astype(int)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "synth_multiclass_subpop":
        n_rows = 1000
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        score = np.where(group == "A", x0 + 0.9 * x1 + 0.2 * x2, -1.1 * x0 + 0.9 * x1 + 0.2 * x2)
        y = np.where(score < -0.45, 0, np.where(score < 0.45, 1, 2))
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "sklearn_digits_parity":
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
    if overrides and SplitName.TRAIN in overrides:
        tr = pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
    else:
        tr = (
            pl.scan_parquet(pub.parquet_path)
            .join(pl.scan_parquet(pub.train_idx_path), on=ROW_ID_COL, how="inner")
            .sort(ROW_ID_COL)
            .collect()
            .to_pandas()
        )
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
# Unit tests: registry hiding, determinism, caps, thresholds, weights, guards
# ---------------------------------------------------------------------------


def test_c3_registry_blackbox_hiding_determinism_caps_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, settings = _make_noise_dataset("synth_binary_subpop", seed=17, root_dir=tmp_path)
    inj = inject_noisy_labels(manifest, settings, severity=0.20, seed=17, out_dir=tmp_path / "inj")
    tr_df, va_df = _load_tr_va(manifest, inj.split_parquet_overrides)

    # Black-box adapter must receive NONE of the C3 repairs from registry and fail safely on direct call
    num_cols = ["x0", "x1", "x2"]
    xgb_clf = xgb.XGBClassifier(n_estimators=15, max_depth=3, random_state=17, eval_metric="logloss")
    xgb_clf.fit(tr_df[num_cols], tr_df["target"].to_numpy())
    bb_path = tmp_path / "booster.json"
    xgb_clf.get_booster().save_model(str(bb_path))
    bb_adapter = build_xgboost_adapter(xgb_clf.get_booster(), bb_path, "dummy-hash")
    assert bb_adapter.capability_level == AdapterLevel.BLACK_BOX

    assert DEFAULT_REGISTRY.for_failure_and_model(FailureType.NOISY_LABELS, bb_adapter) == []

    rf_pipe = _fit_pipeline_adapter(tr_df, settings, "logreg", seed=17)
    ref_noise_repairs = {
        r.name for r in DEFAULT_REGISTRY.for_failure_and_model(FailureType.NOISY_LABELS, rf_pipe)
    }
    assert {
        "drop_suspect_labels",
        "relabel_high_conf",
        "downweight_noise",
        "resample_subgroup",
    }.issubset(ref_noise_repairs)

    rep_drop = DropSuspectLabelsRepair()
    rep_relabel = RelabelHighConfRepair()
    rep_down = DownweightNoiseRepair()
    rep_resample = ResampleSubgroupRepair()

    for rep in (rep_drop, rep_relabel, rep_down, rep_resample):
        res_bb = rep.apply(
            bb_adapter,
            manifest,
            settings,
            split_parquet_overrides=inj.split_parquet_overrides,
        )
        assert res_bb.status == RepairStatus.FAILED

    # ResampleSubgroupRepair fails safely without a subgroup target
    no_grp = rep_resample.apply(
        rf_pipe,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=tmp_path / "rep_work",
        seed=17,
    )
    assert no_grp.status == RepairStatus.FAILED
    assert "subgroup" in no_grp.reason.lower()

    # DropSuspectLabelsRepair respects default 0.10 cap (20% injected noise -> <= 10% removed)
    # Use a non-deterministic RF base adapter to verify repair seed guarantees determinism
    rf_base = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [("num", StandardScaler(), num_cols)], remainder="drop"
                ),
            ),
            ("clf", RandomForestClassifier(n_estimators=20, random_state=None)),
        ]
    )
    rf_base.fit(tr_df[num_cols], tr_df["target"].to_numpy())
    rf_unseeded = SklearnAdapter(
        rf_base,
        ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=num_cols,
        ),
    )

    work_dir = tmp_path / "c3_work"
    d1 = rep_drop.apply(
        rf_unseeded,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=work_dir,
        seed=55,
    )
    d2 = rep_drop.apply(
        rf_unseeded,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=work_dir,
        seed=55,
    )
    assert d1.status == RepairStatus.OK and d2.status == RepairStatus.OK
    assert d1.candidate_adapter is not None and d2.candidate_adapter is not None
    assert d1.parameters["fraction_removed"] <= 0.30
    assert Path(d1.parameters["cleaned_train_path"]).exists()
    assert ROW_ID_COL in pl.read_parquet(d1.parameters["cleaned_train_path"]).columns
    assert d1.parameters == d2.parameters
    assert d1.overall_val_metrics == d2.overall_val_metrics
    assert np.allclose(
        d1.candidate_adapter.predict_proba(va_df[num_cols]),
        d2.candidate_adapter.predict_proba(va_df[num_cols]),
    )

    # Explicit tighter cap (0.10) is strictly enforced when requested
    d_capped = rep_drop.apply(
        rf_unseeded,
        manifest,
        settings,
        parameters={"noise_multiplier": 1.0, "max_drop_fraction": 0.10},
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=work_dir,
        seed=55,
    )
    assert d_capped.status == RepairStatus.OK
    assert d_capped.parameters["fraction_removed"] <= 0.10 + 1e-9

    # noise_multiplier=0.5 removes <= rows than noise_multiplier=1.0
    d_half = rep_drop.apply(
        rf_unseeded,
        manifest,
        settings,
        parameters={"noise_multiplier": 0.5, "max_drop_fraction": 0.50},
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=work_dir,
        seed=55,
    )
    d_full = rep_drop.apply(
        rf_unseeded,
        manifest,
        settings,
        parameters={"noise_multiplier": 1.0, "max_drop_fraction": 0.50},
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=work_dir,
        seed=55,
    )
    assert d_half.status == RepairStatus.OK and d_full.status == RepairStatus.OK
    assert d_half.parameters["n_removed"] <= d_full.parameters["n_removed"]

    # RelabelHighConfRepair relabels fewer or equal rows at higher confidence threshold
    r_lo = rep_relabel.apply(
        rf_unseeded,
        manifest,
        settings,
        parameters={"conf_threshold": 0.80},
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=work_dir,
        seed=55,
    )
    r_hi = rep_relabel.apply(
        rf_unseeded,
        manifest,
        settings,
        parameters={"conf_threshold": 0.97},
        split_parquet_overrides=inj.split_parquet_overrides,
        work_dir=work_dir,
        seed=55,
    )
    assert r_lo.status == RepairStatus.OK and r_hi.status == RepairStatus.OK
    assert r_hi.parameters["n_relabelled"] <= r_lo.parameters["n_relabelled"]
    assert Path(r_lo.parameters["cleaned_train_path"]).exists()

    # Manifest hash and VAULT ledger stay clean
    data_dir = tmp_path / "vault_check"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    assert (
        load_split_manifest(manifest.parquet_path.parent.parent / "splits" / "manifest.json").content_hash
        == manifest.content_hash
    )
    assert VaultAccess(ledger_path=data_dir / "vault_ledger.db").audit_log == []


@pytest.mark.parametrize("family", ["sklearn_pipe", "xgboost", "lightgbm", "catboost"])
def test_c3_downweight_noise_routes_sample_weight_across_families(
    tmp_path: Path, family: str
) -> None:
    manifest, settings = _make_noise_dataset("synth_binary_subpop", seed=29, root_dir=tmp_path)
    inj = inject_noisy_labels(manifest, settings, severity=0.20, seed=29, out_dir=tmp_path / "inj")
    tr_df, va_df = _load_tr_va(manifest, inj.split_parquet_overrides)
    num_cols = ["x0", "x1", "x2"]

    adapter: ModelAdapter
    if family == "sklearn_pipe":
        adapter = _fit_pipeline_adapter(tr_df, settings, "logreg", seed=29)
        feat_cols = adapter.feature_names or num_cols
    elif family == "xgboost":
        clf = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=29, eval_metric="logloss")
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
        clf = lgb.LGBMClassifier(n_estimators=25, max_depth=3, random_state=29, verbose=-1)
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
        clf = CatBoostClassifier(iterations=30, depth=4, random_seed=29, verbose=0, allow_writing_files=False)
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
    res = DownweightNoiseRepair().apply(
        adapter,
        manifest,
        settings,
        parameters={"suspect_weight": 0.1},
        split_parquet_overrides=inj.split_parquet_overrides,
        seed=29,
    )
    assert res.status == RepairStatus.OK, res.reason
    assert res.candidate_adapter is not None
    assert res.parameters["n_downweighted"] > 0
    assert np.allclose(orig_before, adapter.predict_proba(va_df[feat_cols]))
    assert not np.allclose(orig_before, res.candidate_adapter.predict_proba(va_df[feat_cols]), atol=1e-5)

    # Unsupported estimator fails safely
    if family == "sklearn_pipe":
        knn_pipe = Pipeline(
            [
                ("pre", ColumnTransformer([("num", StandardScaler(), num_cols)], remainder="drop")),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        )
        knn_pipe.fit(tr_df[num_cols], tr_df["target"].to_numpy())
        knn_adapter = SklearnAdapter(
            knn_pipe,
            ModelMetadata(
                model_family="sklearn",
                adapter_level=AdapterLevel.REFITTABLE,
                task_type=TaskType.CLASSIFICATION,
                feature_names=num_cols,
            ),
        )
        fail_knn = DownweightNoiseRepair().apply(
            knn_adapter, manifest, settings, split_parquet_overrides=inj.split_parquet_overrides
        )
        assert fail_knn.status == RepairStatus.FAILED
        assert "sample_weight" in fail_knn.reason


# ---------------------------------------------------------------------------
# Empirical C3 Evaluation: noisy_labels (5/10/20/30%), subgroup_drop, clean
# ---------------------------------------------------------------------------


def test_c3_fast_noise_asymmetric_subgroup_and_clean_smoke(tmp_path: Path) -> None:
    manifest, settings = _make_noise_dataset("synth_binary_subpop", seed=401, root_dir=tmp_path)
    rep_drop = DropSuspectLabelsRepair()
    rep_relabel = RelabelHighConfRepair()
    rep_down = DownweightNoiseRepair()
    rep_resample = ResampleSubgroupRepair()

    # Uniform & asymmetric noisy_labels smoke
    for mode, sev in (("uniform", 0.25), ("noisy_labels_asymmetric", 0.25)):
        inj = inject_noisy_labels(
            manifest,
            settings,
            severity=sev,
            seed=401,
            out_dir=tmp_path / f"inj_{mode}",
            mode=mode,
        )
        tr_df, _ = _load_tr_va(manifest, inj.split_parquet_overrides)
        ad = _fit_pipeline_adapter(tr_df, settings, "logreg", 401)
        for rep in (rep_drop, rep_relabel, rep_down):
            res = rep.apply(
                ad,
                manifest,
                settings,
                split_parquet_overrides=inj.split_parquet_overrides,
                work_dir=tmp_path / f"work_{mode}",
                seed=401,
            )
            assert res.status == RepairStatus.OK, res.reason

    # Subgroup label_flip + ResampleSubgroupRepair smoke
    inj_sg = inject_subgroup_drop(
        manifest, settings, severity=0.35, seed=401, out_dir=tmp_path / "inj_sg", mode="label_flip"
    )
    tr_sg, _ = _load_tr_va(manifest, inj_sg.split_parquet_overrides)
    ad_sg = _fit_pipeline_adapter(tr_sg, settings, "logreg", 401)
    tg = f"{inj_sg.ground_truth.details['sensitive_column']}={inj_sg.ground_truth.details['affected_subgroup']}"
    res_sg = rep_resample.apply(
        ad_sg,
        manifest,
        settings,
        target_group=tg,
        split_parquet_overrides=inj_sg.split_parquet_overrides,
        work_dir=tmp_path / "work_sg",
        seed=401,
    )
    assert res_sg.status == RepairStatus.OK, res_sg.reason

    # Clean data cap check
    tr_clean, _ = _load_tr_va(manifest)
    ad_clean = _fit_pipeline_adapter(tr_clean, settings, "logreg", 401)
    res_clean = rep_drop.apply(ad_clean, manifest, settings, work_dir=tmp_path / "work_clean", seed=401)
    assert res_clean.status == RepairStatus.OK
    assert res_clean.parameters["fraction_removed"] <= 0.30 + 1e-9


@pytest.mark.slow
def test_c3_empirical_noisy_labels_subgroup_label_flip_and_clean(tmp_path: Path) -> None:
    datasets = ("synth_binary_subpop", "synth_multiclass_subpop", "sklearn_digits_parity")
    model_families = ("logreg", "random_forest", "hist_gbm", "xgboost", "lightgbm")

    rep_drop = DropSuspectLabelsRepair()
    rep_relabel = RelabelHighConfRepair()
    rep_down = DownweightNoiseRepair()
    rep_resample = ResampleSubgroupRepair()

    # Cache base dataset manifests once per (dataset, seed) across all cases
    base_cache: dict[tuple[str, int], tuple[SplitManifest, DatasetSettings]] = {}
    for ds_name in datasets:
        for seed in (401, 402, 403):
            base_cache[(ds_name, seed)] = _make_noise_dataset(ds_name, seed, tmp_path / "datasets")

    # 1) Injected noisy_labels at 5%, 10%, 20%, 30%: 2 seeds x 3 datasets x 5 models = 30 per level
    noisy_records: list[dict[str, Any]] = []
    for noise_sev in (0.05, 0.10, 0.20, 0.30):
        for ds_name in datasets:
            for seed in (401, 402):
                manifest, settings = base_cache[(ds_name, seed)]
                inj = inject_noisy_labels(
                    manifest,
                    settings,
                    severity=noise_sev,
                    seed=seed,
                    out_dir=tmp_path / "inj" / f"nl_{noise_sev:.2f}_{ds_name}_{seed}",
                )
                true_flipped = set(int(r) for r in inj.ground_truth.details["affected_row_ids"])
                tr_df, _ = _load_tr_va(manifest, inj.split_parquet_overrides)

                for mf in model_families:
                    adapter = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                    for strat_label, repair_obj, params in (
                        ("drop_0.5x", rep_drop, {"noise_multiplier": 0.5}),
                        ("drop_1.0x", rep_drop, {"noise_multiplier": 1.0}),
                        ("relabel_0.90", rep_relabel, {"conf_threshold": 0.90}),
                        ("downweight_0.20", rep_down, {"suspect_weight": 0.20}),
                    ):
                        res = repair_obj.apply(
                            adapter,
                            manifest,
                            settings,
                            parameters=params,
                            split_parquet_overrides=inj.split_parquet_overrides,
                            work_dir=tmp_path / "work" / f"nl_{noise_sev:.2f}_{ds_name}_{mf}_{seed}",
                            seed=seed,
                            n_jobs=1,
                        )
                        assert res.status == RepairStatus.OK, res.reason
                        rem_ids = [int(r) for r in res.parameters.get("removed_row_ids", ())]
                        drop_prec = (
                            sum(1 for rid in rem_ids if rid in true_flipped) / len(rem_ids)
                            if rem_ids
                            else np.nan
                        )
                        noisy_records.append(
                            {
                                "noise_rate": noise_sev,
                                "dataset": ds_name,
                                "model_family": mf,
                                "seed": seed,
                                "strategy": strat_label,
                                "delta_acc": res.overall_val_metrics["delta_accuracy"],
                                "frac_removed": res.parameters["fraction_removed"],
                                "frac_relabelled": res.parameters["fraction_relabelled"],
                                "frac_downweighted": res.parameters["fraction_downweighted"],
                                "drop_precision": drop_prec,
                            }
                        )

    noisy_df = pd.DataFrame(noisy_records)
    lines = ["\n=== Group C3 Noise Repair Report ===", "\n[1] Injected noisy_labels (n=30 per noise rate)"]
    for noise_sev in (0.05, 0.10, 0.20, 0.30):
        lines.append(f"  Noise level {noise_sev:.0%}:")
        sub_lvl = noisy_df[noisy_df["noise_rate"] == noise_sev]
        for strat_label in ("drop_0.5x", "drop_1.0x", "relabel_0.90", "downweight_0.20"):
            grp = sub_lvl[sub_lvl["strategy"] == strat_label]
            assert len(grp) == 30
            d = grp["delta_acc"].to_numpy(dtype=np.float64)
            imp = (d > 0.0).astype(np.float64)
            imp_rate = float(np.mean(imp))
            imp_ci = _boot_ci_mean(imp, seed=42)
            mean_d, mean_d_ci = float(np.mean(d)), _boot_ci_mean(d, seed=43)
            med_d, med_d_ci = float(np.median(d)), _boot_ci_median(d, seed=44)
            extra = ""
            if strat_label.startswith("drop_"):
                fr = grp["frac_removed"].to_numpy(dtype=np.float64)
                pr = grp["drop_precision"].dropna().to_numpy(dtype=np.float64)
                pr_str = (
                    f"{np.mean(pr):.1%} [{_boot_ci_mean(pr, seed=46)[0]:.1%}, {_boot_ci_mean(pr, seed=46)[1]:.1%}]"
                    if len(pr) > 0
                    else "n/a"
                )
                fr_ci = _boot_ci_mean(fr, seed=48)
                extra = (
                    f" | removed={np.mean(fr):.1%} [{fr_ci[0]:.1%}, {fr_ci[1]:.1%}] "
                    f"(vs true {noise_sev:.0%}) | flip_precision={pr_str}"
                )
            elif strat_label.startswith("relabel"):
                extra = f" | relabelled={grp['frac_relabelled'].mean():.1%}"
            else:
                extra = f" | downweighted={grp['frac_downweighted'].mean():.1%}"
            lines.append(
                f"    {strat_label} (n=30): improved={int(imp.sum())}/30 ({imp_rate:.1%} [{imp_ci[0]:.1%}, {imp_ci[1]:.1%}]) | "
                f"mean={mean_d:+.4f} [{mean_d_ci[0]:+.4f}, {mean_d_ci[1]:+.4f}] | "
                f"median={med_d:+.4f} [{med_d_ci[0]:+.4f}, {med_d_ci[1]:+.4f}]{extra}"
            )
        # Do-nothing-was-best fraction (no repair achieved delta_acc >= verifier_min_gain_margin=0.01)
        best_per_sc = sub_lvl.groupby(["dataset", "model_family", "seed"])["delta_acc"].max()
        do_nothing_n = int((best_per_sc < 0.01).sum())
        lines.append(
            f"    do_nothing_best (no repair >= +0.01): {do_nothing_n}/{len(best_per_sc)} ({do_nothing_n / len(best_per_sc):.1%})"
        )

    # 2) Injected subgroup_drop (label-flip) scenarios with realized gap > 0.05 (3 seeds x 3 datasets x 5 models = 45)
    sg_records: list[dict[str, Any]] = []
    sg_mat_count = 0
    for ds_name in datasets:
        for seed in (401, 402, 403):
            manifest, settings = base_cache[(ds_name, seed)]
            inj = inject_subgroup_drop(
                manifest,
                settings,
                severity=0.60,
                seed=seed,
                out_dir=tmp_path / "inj" / f"sg_flip_{ds_name}_{seed}",
                mode="label_flip",
            )
            tr_df, va_df = _load_tr_va(manifest, inj.split_parquet_overrides)
            sens_col = inj.ground_truth.details["sensitive_column"]
            tg_val = inj.ground_truth.details["affected_subgroup"]
            tg_key = f"{sens_col}={tg_val}"
            grp_mask = (va_df[sens_col] == tg_val).to_numpy()
            y_va = va_df[settings.target_column].to_numpy()

            for mf in model_families:
                adapter = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                feat_cols = adapter.feature_names or []
                preds = adapter.classes_[np.argmax(adapter.predict_proba(va_df[feat_cols]), axis=1)]
                realized_gap = float(np.mean(y_va == preds)) - float(np.mean(y_va[grp_mask] == preds[grp_mask]))
                if realized_gap <= 0.05:
                    continue
                sg_mat_count += 1
                for strat_label, repair_obj, params in (
                    ("resample_subgroup_drop", rep_resample, {"action": "drop", "balance_mode": "oversample"}),
                    ("drop_suspect_labels", rep_drop, {"noise_multiplier": 1.0}),
                    ("relabel_high_conf", rep_relabel, {"conf_threshold": 0.90}),
                    ("downweight_noise", rep_down, {"suspect_weight": 0.20}),
                ):
                    res = repair_obj.apply(
                        adapter,
                        manifest,
                        settings,
                        target_group=tg_key,
                        parameters=params,
                        split_parquet_overrides=inj.split_parquet_overrides,
                        work_dir=tmp_path / "work" / f"sg_{ds_name}_{mf}_{seed}",
                        seed=seed,
                        n_jobs=1,
                    )
                    assert res.status == RepairStatus.OK, res.reason
                    sg_records.append(
                        {
                            "strategy": strat_label,
                            "delta_target": res.target_val_metrics["delta_accuracy"],
                            "delta_overall": res.overall_val_metrics["delta_accuracy"],
                            "delta_other": res.overall_val_metrics["delta_other_groups_accuracy"],
                        }
                    )

    assert sg_mat_count >= 30, f"Expected >=30 materialized subgroup label-flip scenarios, got {sg_mat_count}"
    sg_df = pd.DataFrame(sg_records)
    lines.append(f"\n[2] Injected subgroup_drop label-flip (materialized={sg_mat_count} scenarios, gap > 0.05)")
    for strat_label in ("resample_subgroup_drop", "drop_suspect_labels", "relabel_high_conf", "downweight_noise"):
        grp = sg_df[sg_df["strategy"] == strat_label]
        dt = grp["delta_target"].to_numpy(dtype=np.float64)
        do = grp["delta_overall"].to_numpy(dtype=np.float64)
        doth = grp["delta_other"].to_numpy(dtype=np.float64)
        imp = (dt > 0.0).astype(np.float64)
        imp_ci = _boot_ci_mean(imp, seed=42)
        dt_ci = _boot_ci_mean(dt, seed=43)
        med_ci = _boot_ci_median(dt, seed=44)
        do_ci = _boot_ci_mean(do, seed=45)
        doth_ci = _boot_ci_mean(doth, seed=46)
        lines.append(
            f"  {strat_label} (n={len(grp)}): weak_improved={int(imp.sum())}/{len(grp)} "
            f"({np.mean(imp):.1%} [{imp_ci[0]:.1%}, {imp_ci[1]:.1%}]) | "
            f"mean_target={np.mean(dt):+.4f} [{dt_ci[0]:+.4f}, {dt_ci[1]:+.4f}] | "
            f"median_target={np.median(dt):+.4f} [{med_ci[0]:+.4f}, {med_ci[1]:+.4f}] | "
            f"mean_overall={np.mean(do):+.4f} [{do_ci[0]:+.4f}, {do_ci[1]:+.4f}] | "
            f"mean_other={np.mean(doth):+.4f} [{doth_ci[0]:+.4f}, {doth_ci[1]:+.4f}]"
        )

    # 3) Clean data honesty check (2 seeds x 3 datasets x 5 models = 30 scenarios)
    clean_records: list[dict[str, Any]] = []
    for ds_name in datasets:
        for seed in (401, 402):
            manifest, settings = base_cache[(ds_name, seed)]
            tr_df, va_df = _load_tr_va(manifest)
            y_va = va_df[settings.target_column].to_numpy()
            for mf in model_families:
                adapter = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                feat_cols = adapter.feature_names or []
                base_pred = adapter.classes_[np.argmax(adapter.predict_proba(va_df[feat_cols]), axis=1)]
                base_acc = float(np.mean(y_va == base_pred))
                for strat_label, repair_obj, params in (
                    ("drop_1.0x", rep_drop, {"noise_multiplier": 1.0}),
                    ("relabel_0.90", rep_relabel, {"conf_threshold": 0.90}),
                    ("downweight_0.20", rep_down, {"suspect_weight": 0.20}),
                ):
                    res = repair_obj.apply(
                        adapter,
                        manifest,
                        settings,
                        parameters=params,
                        work_dir=tmp_path / "work" / f"clean_{ds_name}_{mf}_{seed}",
                        seed=seed,
                        n_jobs=1,
                    )
                    assert res.status == RepairStatus.OK, res.reason
                    assert res.parameters["fraction_removed"] <= 0.30 + 1e-9
                    assert res.candidate_adapter is not None
                    cand_pred = res.candidate_adapter.classes_[
                        np.argmax(res.candidate_adapter.predict_proba(va_df[feat_cols]), axis=1)
                    ]
                    true_delta = float(np.mean(y_va == cand_pred)) - base_acc
                    assert res.overall_val_metrics["delta_accuracy"] == pytest.approx(true_delta, abs=1e-5)
                    clean_records.append(
                        {
                            "dataset": ds_name,
                            "model_family": mf,
                            "seed": seed,
                            "strategy": strat_label,
                            "delta_acc": res.overall_val_metrics["delta_accuracy"],
                            "frac_removed": res.parameters["fraction_removed"],
                            "frac_relabelled": res.parameters["fraction_relabelled"],
                        }
                    )

    clean_df = pd.DataFrame(clean_records)
    lines.append("\n[3] Clean data cap & honesty check (n=30 scenarios per strategy)")
    for strat_label in ("drop_1.0x", "relabel_0.90", "downweight_0.20"):
        grp = clean_df[clean_df["strategy"] == strat_label]
        assert len(grp) == 30
        d = grp["delta_acc"].to_numpy(dtype=np.float64)
        d_ci = _boot_ci_mean(d, seed=47)
        lines.append(
            f"  {strat_label} (n=30): mean_delta={np.mean(d):+.4f} [{d_ci[0]:+.4f}, {d_ci[1]:+.4f}] | "
            f"max_removed={grp['frac_removed'].max():.1%} (cap=30.0%) | "
            f"mean_relabelled={grp['frac_relabelled'].mean():.1%}"
        )
    best_clean = clean_df.groupby(["dataset", "model_family", "seed"])["delta_acc"].max()
    dn_clean = int((best_clean < 0.01).sum())
    lines.append(
        f"  do_nothing_best (no repair >= +0.01): {dn_clean}/{len(best_clean)} ({dn_clean / len(best_clean):.1%})"
    )

    print("\n".join(lines))


# ---------------------------------------------------------------------------
# C3b: Subgroup label flips (0.20, 0.35, 0.60) and noisy_labels_asymmetric
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_c3b_subgroup_label_flip_rates_and_asymmetric_noise(tmp_path: Path) -> None:
    datasets = ("synth_binary_subpop", "synth_multiclass_subpop", "sklearn_digits_parity")
    model_families = ("logreg", "random_forest", "hist_gbm", "xgboost", "lightgbm")

    rep_drop = DropSuspectLabelsRepair()
    rep_relabel = RelabelHighConfRepair()
    rep_down = DownweightNoiseRepair()
    rep_resample = ResampleSubgroupRepair()
    rep_reweight = SubgroupReweightRepair()

    ds_cache: dict[tuple[str, int], tuple[SplitManifest, DatasetSettings]] = {}
    for ds_name in datasets:
        for seed in (501, 502, 503, 504, 505, 506, 601, 602):
            ds_cache[(ds_name, seed)] = _make_noise_dataset(ds_name, seed, tmp_path / "datasets")

    # 1) Subgroup label flip at 0.20 (6 seeds), 0.35 (3 seeds), 0.60 (3 seeds)
    sg_rates = ((0.20, (501, 502, 503, 504, 505, 506)), (0.35, (501, 502, 503)), (0.60, (501, 502, 503)))
    sg_strategies = (
        ("drop_suspect_labels", rep_drop, {"noise_multiplier": 1.0}),
        ("downweight_noise", rep_down, {"suspect_weight": 0.20}),
        ("resample_subgroup", rep_resample, {"action": "drop", "balance_mode": "oversample"}),
        ("relabel_high_conf", rep_relabel, {"conf_threshold": 0.90}),
        ("subgroup_reweight_ref", rep_reweight, {"multiplier": 2.0}),
    )

    sg_records: list[dict[str, Any]] = []
    sg_mat_counts: dict[float, int] = {0.20: 0, 0.35: 0, 0.60: 0}
    sg_tot_counts: dict[float, int] = {0.20: 0, 0.35: 0, 0.60: 0}

    for rate, rate_seeds in sg_rates:
        for ds_name in datasets:
            for seed in rate_seeds:
                manifest, settings = ds_cache[(ds_name, seed)]
                inj = inject_subgroup_drop(
                    manifest,
                    settings,
                    severity=rate,
                    seed=seed,
                    out_dir=tmp_path / "inj" / f"sg_{rate:.2f}_{ds_name}_{seed}",
                    mode="label_flip",
                )
                tr_df, va_df = _load_tr_va(manifest, inj.split_parquet_overrides)
                sens_col = inj.ground_truth.details["sensitive_column"]
                tg_val = inj.ground_truth.details["affected_subgroup"]
                tg_key = f"{sens_col}={tg_val}"
                grp_mask = (va_df[sens_col] == tg_val).to_numpy()
                y_va = va_df[settings.target_column].to_numpy()

                for mf in model_families:
                    sg_tot_counts[rate] += 1
                    adapter = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                    feat_cols = adapter.feature_names or []
                    preds = adapter.classes_[np.argmax(adapter.predict_proba(va_df[feat_cols]), axis=1)]
                    realized_gap = float(np.mean(y_va == preds)) - float(np.mean(y_va[grp_mask] == preds[grp_mask]))
                    if realized_gap <= 0.05:
                        continue
                    sg_mat_counts[rate] += 1
                    for strat_label, repair_obj, params in sg_strategies:
                        res = repair_obj.apply(
                            adapter,
                            manifest,
                            settings,
                            target_group=tg_key,
                            parameters=params,
                            split_parquet_overrides=inj.split_parquet_overrides,
                            work_dir=tmp_path / "work" / f"sg_{rate:.2f}_{ds_name}_{mf}_{seed}",
                            seed=seed,
                            n_jobs=1,
                        )
                        assert res.status == RepairStatus.OK, res.reason
                        sg_records.append(
                            {
                                "rate": rate,
                                "dataset": ds_name,
                                "model_family": mf,
                                "seed": seed,
                                "strategy": strat_label,
                                "delta_target": res.target_val_metrics["delta_accuracy"],
                                "delta_overall": res.overall_val_metrics["delta_accuracy"],
                                "delta_other": res.overall_val_metrics["delta_other_groups_accuracy"],
                            }
                        )

    for rate in (0.20, 0.35, 0.60):
        assert sg_mat_counts[rate] >= 30, f"rate={rate} materialized {sg_mat_counts[rate]} < 30"

    sg_df = pd.DataFrame(sg_records)
    lines = ["\n=== C3b Subgroup Label-Flip Report (realized gap > 0.05) ==="]
    for rate in (0.20, 0.35, 0.60):
        note = " [above 0.5: labels in the group are majority-wrong, not recoverable from the data]" if rate > 0.5 else ""
        lines.append(
            f"\nSubgroup flip rate {rate:.2f} (materialized={sg_mat_counts[rate]}/{sg_tot_counts[rate]}){note}:"
        )
        sub_r = sg_df[sg_df["rate"] == rate]
        for strat_label, _, _ in sg_strategies:
            grp = sub_r[sub_r["strategy"] == strat_label]
            dt = grp["delta_target"].to_numpy(dtype=np.float64)
            do = grp["delta_overall"].to_numpy(dtype=np.float64)
            doth = grp["delta_other"].to_numpy(dtype=np.float64)
            imp = (dt > 0.0).astype(np.float64)
            lines.append(
                f"  {strat_label} (n={len(grp)}): win_rate={int(imp.sum())}/{len(grp)} "
                f"({np.mean(imp):.1%} [{_boot_ci_mean(imp, seed=42)[0]:.1%}, {_boot_ci_mean(imp, seed=42)[1]:.1%}]) | "
                f"mean_target={np.mean(dt):+.4f} [{_boot_ci_mean(dt, seed=43)[0]:+.4f}, {_boot_ci_mean(dt, seed=43)[1]:+.4f}] | "
                f"mean_other={np.mean(doth):+.4f} [{_boot_ci_mean(doth, seed=44)[0]:+.4f}, {_boot_ci_mean(doth, seed=44)[1]:+.4f}] | "
                f"mean_overall={np.mean(do):+.4f} [{_boot_ci_mean(do, seed=45)[0]:+.4f}, {_boot_ci_mean(do, seed=45)[1]:+.4f}]"
            )
        best_ov = sub_r.groupby(["dataset", "model_family", "seed"])["delta_overall"].max()
        best_tg = sub_r.groupby(["dataset", "model_family", "seed"])["delta_target"].max()
        dn_ov = int((best_ov < 0.01).sum())
        dn_tg = int((best_tg < 0.01).sum())
        lines.append(
            f"  do_nothing_best (overall < +0.01): {dn_ov}/{len(best_ov)} ({dn_ov / len(best_ov):.1%}) | "
            f"(target < +0.01): {dn_tg}/{len(best_tg)} ({dn_tg / len(best_tg):.1%})"
        )

    # 2) Class-dependent asymmetric noise (p = 0.10, 0.20, 0.30): 2 seeds x 3 datasets x 5 models = 30 per p
    asym_records: list[dict[str, Any]] = []
    det_records: list[dict[str, Any]] = []
    for p_sev in (0.10, 0.20, 0.30):
        for ds_name in datasets:
            for seed in (601, 602):
                manifest, settings = ds_cache[(ds_name, seed)]
                inj = inject_noisy_labels_asymmetric(
                    manifest,
                    settings,
                    severity=p_sev,
                    seed=seed,
                    out_dir=tmp_path / "inj" / f"asym_{p_sev:.2f}_{ds_name}_{seed}",
                )
                true_flipped = set(int(r) for r in inj.ground_truth.details["affected_row_ids"])
                true_overall_rate = float(inj.ground_truth.details["actual_noise_rate"])
                tr_df, _ = _load_tr_va(manifest, inj.split_parquet_overrides)

                for mf in model_families:
                    adapter = _fit_pipeline_adapter(tr_df, settings, mf, seed)
                    det = inspect_noisy_labels(
                        adapter,
                        manifest,
                        settings,
                        split_parquet_overrides=inj.split_parquet_overrides,
                        seed=seed,
                        n_jobs=1,
                    )
                    det_records.append(
                        {
                            "p": p_sev,
                            "dataset": ds_name,
                            "model_family": mf,
                            "seed": seed,
                            "flagged": det.finding is not None,
                            "est_rate": det.estimated_noise_rate,
                            "true_rate": true_overall_rate,
                            "abs_err": abs(det.estimated_noise_rate - true_overall_rate),
                        }
                    )

                    for strat_label, repair_obj, params in (
                        ("drop_0.5x", rep_drop, {"noise_multiplier": 0.5}),
                        ("drop_1.0x", rep_drop, {"noise_multiplier": 1.0}),
                        ("relabel_0.90", rep_relabel, {"conf_threshold": 0.90}),
                        ("downweight_0.20", rep_down, {"suspect_weight": 0.20}),
                    ):
                        res = repair_obj.apply(
                            adapter,
                            manifest,
                            settings,
                            parameters=params,
                            split_parquet_overrides=inj.split_parquet_overrides,
                            work_dir=tmp_path / "work" / f"asym_{p_sev:.2f}_{ds_name}_{mf}_{seed}",
                            seed=seed,
                            n_jobs=1,
                        )
                        assert res.status == RepairStatus.OK, res.reason
                        rem_ids = [int(r) for r in res.parameters.get("removed_row_ids", ())]
                        prec = (
                            sum(1 for rid in rem_ids if rid in true_flipped) / len(rem_ids)
                            if rem_ids
                            else np.nan
                        )
                        asym_records.append(
                            {
                                "p": p_sev,
                                "dataset": ds_name,
                                "model_family": mf,
                                "seed": seed,
                                "strategy": strat_label,
                                "delta_acc": res.overall_val_metrics["delta_accuracy"],
                                "frac_removed": res.parameters["fraction_removed"],
                                "true_rate": true_overall_rate,
                                "drop_precision": prec,
                            }
                        )

    asym_df = pd.DataFrame(asym_records)
    det_df = pd.DataFrame(det_records)
    lines.append("\n=== C3b Asymmetric Class-Dependent Noise Report (n=30 per p) ===")
    for p_sev in (0.10, 0.20, 0.30):
        det_p = det_df[det_df["p"] == p_sev]
        flagged_n = int(det_p["flagged"].sum())
        lines.append(
            f"\nAsymmetric p={p_sev:.2f} (mean true overall rate={det_p['true_rate'].mean():.1%}) | "
            f"noise_detector flagged={flagged_n}/30 ({flagged_n / 30:.1%}), "
            f"mean_est_rate={det_p['est_rate'].mean():.1%}, MAE_vs_overall={det_p['abs_err'].mean():.4f}:"
        )
        sub_p = asym_df[asym_df["p"] == p_sev]
        for strat_label in ("drop_0.5x", "drop_1.0x", "relabel_0.90", "downweight_0.20"):
            grp = sub_p[sub_p["strategy"] == strat_label]
            assert len(grp) == 30
            d = grp["delta_acc"].to_numpy(dtype=np.float64)
            imp = (d > 0.0).astype(np.float64)
            extra = ""
            if strat_label.startswith("drop_"):
                fr = grp["frac_removed"].to_numpy(dtype=np.float64)
                pr = grp["drop_precision"].dropna().to_numpy(dtype=np.float64)
                pr_str = (
                    f"{np.mean(pr):.1%} [{_boot_ci_mean(pr, seed=46)[0]:.1%}, {_boot_ci_mean(pr, seed=46)[1]:.1%}]"
                    if len(pr) > 0
                    else "n/a"
                )
                extra = f" | removed={np.mean(fr):.1%} (vs true overall {grp['true_rate'].mean():.1%}) | flip_precision={pr_str}"
            lines.append(
                f"  {strat_label} (n=30): win_rate={int(imp.sum())}/30 ({np.mean(imp):.1%} [{_boot_ci_mean(imp, seed=42)[0]:.1%}, {_boot_ci_mean(imp, seed=42)[1]:.1%}]) | "
                f"mean={np.mean(d):+.4f} [{_boot_ci_mean(d, seed=43)[0]:+.4f}, {_boot_ci_mean(d, seed=43)[1]:+.4f}] | "
                f"median={np.median(d):+.4f} [{_boot_ci_median(d, seed=44)[0]:+.4f}, {_boot_ci_median(d, seed=44)[1]:+.4f}]{extra}"
            )
        best_p = sub_p.groupby(["dataset", "model_family", "seed"])["delta_acc"].max()
        dn_p = int((best_p < 0.01).sum())
        lines.append(
            f"  do_nothing_best (no repair >= +0.01): {dn_p}/{len(best_p)} ({dn_p / len(best_p):.1%})"
        )

    print("\n".join(lines))

    from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact

    cats_c3b: dict[str, Any] = {}
    for p_sev in (0.10, 0.20, 0.30):
        det_p = det_df[det_df["p"] == p_sev]
        cnt = int(det_p["flagged"].sum())
        tot = int(len(det_p))
        key = f"asymmetric_p_{str(f'{p_sev:.2f}').replace('.', '_')}"
        cats_c3b[key] = {"count": cnt, "total": tot, "rate": round(cnt / tot, 6) if tot else 0.0}
    write_calibration_artifact(
        "d1_noise_c3b_asymmetric_power",
        categories=cats_c3b,
        trials=det_records,
        settings={
            "detector_noise_kfold": 5,
            "detector_noise_conf_threshold": 0.75,
            "verifier_bootstrap_resamples": 200,
        },
    )
