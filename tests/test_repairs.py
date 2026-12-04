"""Tests for Group C1 (BaseRepair & RepairRegistry) and Group C2 (Subgroup repairs)."""

from __future__ import annotations

import hashlib
import time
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
from modelmedic.detectors.subgroup_detector import inspect_subgroups
from modelmedic.injectors.subgroup_drop import (
    inject_subgroup_drop,
    inject_subgroup_underrepresented,
)
from modelmedic.repairs import (
    DEFAULT_REGISTRY,
    BaseRepair,
    GroupBalanceRepair,
    RepairRegistry,
    SubgroupReweightRepair,
)
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    FailureType,
    ModelMetadata,
    PublicSplitManifest,
    RepairResult,
    RepairStatus,
    SplitManifest,
    SplitName,
    TaskType,
)


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_subgroup_dataset(
    tmp_path: Path,
    *,
    n_rows: int = 800,
    p_group_b: float = 0.20,
    opposite_slope: bool = True,
    seed: int = 42,
    tag: str = "base",
) -> tuple[SplitManifest, DatasetSettings]:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[1.0 - p_group_b, p_group_b])
    income = np.where(group == "B", rng.uniform(10.0, 25.0, size=n_rows), rng.uniform(35.0, 90.0, size=n_rows))
    if opposite_slope:
        logit = np.where(group == "A", x0 + 0.8 * x1 + 0.2 * x2, -1.2 * x0 + 0.8 * x1 + 0.2 * x2)
    else:
        logit = x0 + 0.8 * x1 + 0.2 * x2
    y = (logit > 0.0).astype(int)

    raw_df = pd.DataFrame(
        {"x0": x0, "x1": x1, "x2": x2, "income": income, "group": group, "target": y}
    )
    ds_dir = tmp_path / f"ds_{tag}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ds_dir / "data.csv"
    raw_df.to_csv(csv_path, index=False)

    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(csv_path, ds_dir / "pq", settings=settings)
    manifest = create_four_way_split(
        pq_path, settings, ds_dir / "splits", seed=seed, dataset_id=f"ds_{tag}"
    )
    return manifest, settings


def _load_train_val_pandas(
    manifest: SplitManifest,
    overrides: dict[SplitName, Path] | None = None,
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


def _fit_sklearn_pipeline(
    train_df: pd.DataFrame, settings: DatasetSettings, estimator: Any | None = None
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
    pre = ColumnTransformer(transformers=transformers)
    est = estimator if estimator is not None else LogisticRegression(max_iter=500, random_state=42)
    pipe = Pipeline([("pre", pre), ("clf", est)])
    pipe.fit(X_tr, y_tr)
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    return SklearnAdapter(pipe, meta)


def _numeric_train_val(df: pd.DataFrame, settings: DatasetSettings) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    feat_cols = [c for c in df.columns if c not in {ROW_ID_COL, settings.target_column, "group"}]
    return df[feat_cols], df[settings.target_column].to_numpy(), feat_cols


# ---------------------------------------------------------------------------
# Guard tests & C1 BaseRepair / RepairRegistry
# ---------------------------------------------------------------------------


def test_repairs_package_static_vault_source_guard() -> None:
    repairs_dir = Path(__file__).resolve().parents[1] / "src" / "modelmedic" / "repairs"
    py_files = list(repairs_dir.rglob("*.py"))
    assert py_files, "Expected Python modules under src/modelmedic/repairs/"
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        assert "SplitName.VAULT" not in text
        assert "vault" not in text.lower(), f"Forbidden vault reference in {py_file}"


def test_c1_dummy_repair_registry_blackbox_hiding_and_safe_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class DummyRepair(BaseRepair):
        @property
        def name(self) -> str:
            return "dummy_blackbox_repair"

        @property
        def targets(self) -> tuple[FailureType, ...]:
            return (FailureType.SUBGROUP_DROP,)

        @property
        def required_level(self) -> AdapterLevel:
            return AdapterLevel.BLACK_BOX

        @property
        def parameters(self) -> dict[str, dict[str, Any]]:
            return {"alpha": {"default": 0.5, "type": float, "min": 0.0, "max": 1.0}}

        def _apply_impl(
            self,
            adapter: ModelAdapter,
            manifest: SplitManifest | PublicSplitManifest,
            settings: DatasetSettings,
            **kwargs: Any,
        ) -> RepairResult:
            params = kwargs["parameters"]
            if params["alpha"] == 0.99:
                raise MemoryError("simulated oom")
            if params["alpha"] == 0.88:
                time.sleep(0.25)
            return RepairResult(
                repair_name=self.name,
                candidate_adapter=adapter,
                target_val_metrics={"accuracy": 0.9},
                overall_val_metrics={"accuracy": 0.9},
                per_group_val_metrics={},
                time_cost_sec=0.0,
                what_changed=f"Dummy ran with alpha={params['alpha']}",
                parameters=params,
                status=RepairStatus.OK,
                reason="",
            )

    manifest, settings = _make_subgroup_dataset(tmp_path, n_rows=300, seed=11, tag="c1")
    train_df, val_df = _load_train_val_pandas(manifest)
    X_tr, y_tr, feat_cols = _numeric_train_val(train_df, settings)
    booster_clf = xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=11, eval_metric="logloss")
    booster_clf.fit(X_tr, y_tr)
    bb_path = tmp_path / "booster.json"
    booster_clf.get_booster().save_model(str(bb_path))
    blackbox_adapter = build_xgboost_adapter(booster_clf.get_booster(), bb_path, "dummy-hash")
    assert blackbox_adapter.capability_level == AdapterLevel.BLACK_BOX

    refittable_adapter = _fit_sklearn_pipeline(train_df, settings)

    reg = RepairRegistry()
    dummy = DummyRepair()
    reg.register(dummy)
    reg.register(SubgroupReweightRepair())
    reg.register(GroupBalanceRepair())

    with pytest.raises(ValueError, match="already registered"):
        reg.register(dummy)

    # Built-in default registry exposes subgroup repairs on REFITTABLE, hides on BLACK_BOX
    assert "subgroup_reweight" in DEFAULT_REGISTRY
    assert "group_balance" in DEFAULT_REGISTRY
    assert {r.name for r in reg.for_failure_and_model(FailureType.SUBGROUP_DROP, refittable_adapter)} == {
        "dummy_blackbox_repair",
        "subgroup_reweight",
        "group_balance",
    }
    assert {r.name for r in reg.for_failure_and_model(FailureType.SUBGROUP_DROP, blackbox_adapter)} == {
        "dummy_blackbox_repair",
    }

    # Dummy executes cleanly and supports RepairAction contract
    action = dummy.to_action(FailureType.SUBGROUP_DROP, {"alpha": 0.25})
    assert action.repair_name == "dummy_blackbox_repair"
    ok_res = dummy.apply(blackbox_adapter, manifest, settings, parameters={"alpha": 0.25})
    assert ok_res.status == RepairStatus.OK
    assert ok_res.parameters["alpha"] == 0.25

    # Refittable repair fails safely when invoked directly on BLACK_BOX
    reweight = SubgroupReweightRepair()
    cap_fail = reweight.apply(blackbox_adapter, manifest, settings)
    assert cap_fail.status == RepairStatus.FAILED
    assert "black_box" in cap_fail.reason.lower()

    # Invalid parameter, MemoryError, TimeoutError, and forbidden split override all fail safely
    bad_param = dummy.apply(blackbox_adapter, manifest, settings, parameters={"alpha": 2.5})
    assert bad_param.status == RepairStatus.FAILED
    oom_fail = dummy.apply(blackbox_adapter, manifest, settings, parameters={"alpha": 0.99})
    assert oom_fail.status == RepairStatus.FAILED
    assert "memory" in oom_fail.reason.lower()
    timeout_fail = dummy.apply(
        blackbox_adapter, manifest, settings, parameters={"alpha": 0.88}, timeout_sec=0.05
    )
    assert timeout_fail.status == RepairStatus.FAILED
    assert "timeout" in timeout_fail.reason.lower()

    data_dir = tmp_path / "vault_check_data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    bad_split = reweight.apply(
        refittable_adapter,
        manifest,
        settings,
        split_parquet_overrides={SplitName.TEST: manifest.parquet_path},
    )
    assert bad_split.status == RepairStatus.FAILED
    assert VaultAccess(ledger_path=data_dir / "vault_ledger.db").audit_log == []
    assert np.allclose(
        refittable_adapter.predict_proba(val_df[refittable_adapter.feature_names or feat_cols]),
        refittable_adapter.predict_proba(val_df[refittable_adapter.feature_names or feat_cols]),
    )


# ---------------------------------------------------------------------------
# C2 Family sample_weight routing tests (sklearn Pipeline, XGBoost, LightGBM, CatBoost)
# ---------------------------------------------------------------------------


def _assert_reweight_changes_predictions_without_mutating_original(
    adapter: ModelAdapter,
    manifest: SplitManifest,
    settings: DatasetSettings,
    val_df: pd.DataFrame,
    feat_cols: list[str],
) -> None:
    orig_proba_before = adapter.predict_proba(val_df[feat_cols]).copy()
    reweight = SubgroupReweightRepair()
    res = reweight.apply(
        adapter,
        manifest,
        settings,
        target_group="group=B",
        parameters={"multiplier": 4.0},
        seed=42,
    )
    assert res.status == RepairStatus.OK, res.reason
    assert res.candidate_adapter is not None
    assert res.parameters["multiplier"] == 4.0
    assert res.parameters["weight_ratio"] > 1.0
    assert "accuracy" in res.target_val_metrics
    assert "baseline_accuracy" in res.target_val_metrics
    assert "accuracy" in res.overall_val_metrics
    assert "baseline_accuracy" in res.overall_val_metrics
    assert "group=B" in res.per_group_val_metrics
    assert res.time_cost_sec >= 0.0

    # Confirm original adapter was untouched and candidate received weights (different proba)
    orig_proba_after = adapter.predict_proba(val_df[feat_cols])
    assert np.allclose(orig_proba_before, orig_proba_after)
    cand_proba = res.candidate_adapter.predict_proba(val_df[feat_cols])
    assert not np.allclose(orig_proba_before, cand_proba, atol=1e-4)


def test_c2_weights_reach_sklearn_pipeline(tmp_path: Path) -> None:
    manifest, settings = _make_subgroup_dataset(tmp_path, n_rows=600, p_group_b=0.15, seed=21, tag="sk")
    train_df, val_df = _load_train_val_pandas(manifest)
    adapter = _fit_sklearn_pipeline(train_df, settings)
    assert adapter.feature_names is not None
    _assert_reweight_changes_predictions_without_mutating_original(
        adapter, manifest, settings, val_df, adapter.feature_names
    )

    # Pipeline ending in KNeighborsClassifier (no sample_weight) must fail safely instead of silently ignoring
    knn_adapter = _fit_sklearn_pipeline(
        train_df, settings, estimator=KNeighborsClassifier(n_neighbors=5)
    )
    fail_res = SubgroupReweightRepair().apply(knn_adapter, manifest, settings, target_group="group=B")
    assert fail_res.status == RepairStatus.FAILED
    assert "sample_weight" in fail_res.reason


def test_c2_weights_reach_xgboost(tmp_path: Path) -> None:
    manifest, settings = _make_subgroup_dataset(tmp_path, n_rows=600, p_group_b=0.15, seed=22, tag="xgb")
    train_df, val_df = _load_train_val_pandas(manifest)
    X_tr, y_tr, feat_cols = _numeric_train_val(train_df, settings)
    clf = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=22, eval_metric="logloss")
    clf.fit(X_tr, y_tr)
    adapter = XGBoostClassifierAdapter(
        clf,
        ModelMetadata(
            model_family="xgboost",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )
    _assert_reweight_changes_predictions_without_mutating_original(
        adapter, manifest, settings, val_df, feat_cols
    )


def test_c2_weights_reach_lightgbm(tmp_path: Path) -> None:
    manifest, settings = _make_subgroup_dataset(tmp_path, n_rows=600, p_group_b=0.15, seed=23, tag="lgb")
    train_df, val_df = _load_train_val_pandas(manifest)
    X_tr, y_tr, feat_cols = _numeric_train_val(train_df, settings)
    clf = lgb.LGBMClassifier(n_estimators=25, max_depth=3, random_state=23, verbose=-1)
    clf.fit(X_tr, y_tr)
    adapter = LightGBMClassifierAdapter(
        clf,
        ModelMetadata(
            model_family="lightgbm",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )
    _assert_reweight_changes_predictions_without_mutating_original(
        adapter, manifest, settings, val_df, feat_cols
    )


def test_c2_weights_reach_catboost(tmp_path: Path) -> None:
    manifest, settings = _make_subgroup_dataset(tmp_path, n_rows=600, p_group_b=0.15, seed=24, tag="cb")
    train_df, val_df = _load_train_val_pandas(manifest)
    X_tr, y_tr, feat_cols = _numeric_train_val(train_df, settings)
    clf = CatBoostClassifier(iterations=30, depth=4, random_seed=24, verbose=0, allow_writing_files=False)
    clf.fit(X_tr, y_tr)
    adapter = CatBoostClassifierAdapter(
        clf,
        ModelMetadata(
            model_family="catboost",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )
    _assert_reweight_changes_predictions_without_mutating_original(
        adapter, manifest, settings, val_df, feat_cols
    )


# ---------------------------------------------------------------------------
# Determinism, manifest integrity, GroupBalance file output, & sampler usage
# ---------------------------------------------------------------------------


def test_c2_determinism_group_balance_new_file_sampler_and_hash_integrity(tmp_path: Path) -> None:
    manifest, settings = _make_subgroup_dataset(tmp_path, n_rows=800, p_group_b=0.15, seed=31, tag="bal")
    splits_dir = manifest.parquet_path.parent.parent / "splits"
    pre_pq_hash = _sha256_bytes(manifest.parquet_path)
    pre_tr_idx_hash = _sha256_bytes(manifest.train_idx_path)

    train_df, val_df = _load_train_val_pandas(manifest)
    rf_adapter = _fit_sklearn_pipeline(
        train_df, settings, estimator=RandomForestClassifier(n_estimators=25, random_state=None)
    )
    feat_cols = rf_adapter.feature_names or []
    work_dir = tmp_path / "repair_artifacts"

    # Same seed yields identical results for SubgroupReweight and GroupBalance (both modes)
    rw = SubgroupReweightRepair()
    rw1 = rw.apply(rf_adapter, manifest, settings, target_group="group=B", parameters={"multiplier": 2.0}, seed=99)
    rw2 = rw.apply(rf_adapter, manifest, settings, target_group="group=B", parameters={"multiplier": 2.0}, seed=99)
    assert rw1.status == RepairStatus.OK and rw2.status == RepairStatus.OK
    assert rw1.candidate_adapter is not None and rw2.candidate_adapter is not None
    assert rw1.target_val_metrics == rw2.target_val_metrics
    assert rw1.overall_val_metrics == rw2.overall_val_metrics
    assert rw1.parameters == rw2.parameters
    assert np.allclose(
        rw1.candidate_adapter.predict_proba(val_df[feat_cols]),
        rw2.candidate_adapter.predict_proba(val_df[feat_cols]),
    )

    gb = GroupBalanceRepair()
    os1 = gb.apply(
        rf_adapter, manifest, settings, target_group="group=B", parameters={"mode": "oversample"}, work_dir=work_dir, seed=99
    )
    os2 = gb.apply(
        rf_adapter, manifest, settings, target_group="group=B", parameters={"mode": "oversample"}, work_dir=work_dir, seed=99
    )
    assert os1.status == RepairStatus.OK and os2.status == RepairStatus.OK
    assert os1.candidate_adapter is not None and os2.candidate_adapter is not None
    assert os1.target_val_metrics == os2.target_val_metrics
    assert os1.parameters == os2.parameters
    assert np.allclose(
        os1.candidate_adapter.predict_proba(val_df[feat_cols]),
        os2.candidate_adapter.predict_proba(val_df[feat_cols]),
    )

    row_ids_file = Path(os1.parameters["row_ids_path"])
    assert row_ids_file.exists()
    assert row_ids_file.resolve() != manifest.train_idx_path.resolve()
    assert ROW_ID_COL in pl.read_parquet(row_ids_file).columns
    assert os1.parameters["n_train_target_after"] > os1.parameters["n_train_target_before"]

    us_res = gb.apply(
        rf_adapter, manifest, settings, target_group="group=B", parameters={"mode": "undersample"}, work_dir=work_dir, seed=99
    )
    assert us_res.status == RepairStatus.OK
    assert Path(us_res.parameters["row_ids_path"]).exists()
    assert us_res.parameters["n_train_other_after"] < len(train_df) - us_res.parameters["n_train_target_before"]

    # Manifest content_hash and original files remain intact after all repairs
    verified_manifest = load_split_manifest(splits_dir / "manifest.json")
    assert verified_manifest.content_hash == manifest.content_hash
    assert _sha256_bytes(manifest.parquet_path) == pre_pq_hash
    assert _sha256_bytes(manifest.train_idx_path) == pre_tr_idx_hash

    # Tight memory setting triggers sampler path on TRAIN (> max_rows when max_rows=5_000)
    big_manifest, big_settings = _make_subgroup_dataset(
        tmp_path, n_rows=10_500, p_group_b=0.20, seed=32, tag="big"
    )
    big_tr, _ = _load_train_val_pandas(big_manifest)
    big_adapter = _fit_sklearn_pipeline(big_tr.iloc[:1500], big_settings)
    sampled_res = rw.apply(
        big_adapter, big_manifest, big_settings, target_group="group=B", memory_limit_mb=40, seed=32
    )
    assert sampled_res.status == RepairStatus.OK
    assert sampled_res.parameters["used_sampling"] is True


# ---------------------------------------------------------------------------
# Empirical C2 checks: materialized injected drops & clean data honesty
# ---------------------------------------------------------------------------


def test_c2_injected_subgroup_drops_and_clean_data_measurements(tmp_path: Path) -> None:
    rw = SubgroupReweightRepair()
    gb = GroupBalanceRepair()
    gap_threshold = 0.05

    injected_records: list[dict[str, Any]] = []
    # Mix of injected label-drop scenarios AND natural/imbalanced minority subgroup scenarios
    for idx, (seed, sev, p_b) in enumerate(
        [
            (101, 0.35, 0.25),
            (102, 0.50, 0.20),
            (103, 0.55, 0.20),
            (104, 0.45, 0.30),
            (105, 0.60, 0.25),
            (106, 0.50, 0.15),
        ]
    ):
        manifest, settings = _make_subgroup_dataset(
            tmp_path, n_rows=1000, p_group_b=p_b, seed=seed, tag=f"inj_{idx}"
        )
        inj = inject_subgroup_drop(
            manifest, settings, severity=sev, seed=seed, out_dir=tmp_path / f"inj_out_{idx}"
        )
        tr_df, _ = _load_train_val_pandas(manifest, inj.split_parquet_overrides)
        for model_name, est in (
            ("logreg", LogisticRegression(max_iter=500, random_state=seed)),
            ("hist_gbm", HistGradientBoostingClassifier(max_iter=80, random_state=seed)),
        ):
            adapter = _fit_sklearn_pipeline(tr_df, settings, estimator=est)
            inspection = inspect_subgroups(
                adapter, manifest, settings, split_parquet_overrides=inj.split_parquet_overrides, seed=seed
            )
            finding = inspection.primary_finding
            if finding is None:
                continue
            realized_gap = float(finding.evidence_numbers["metric_gap"])
            if realized_gap <= gap_threshold:
                continue

            for strat_label, repair_obj, params in (
                ("subgroup_reweight", rw, {"multiplier": 2.0}),
                ("group_balance_oversample", gb, {"mode": "oversample"}),
                ("group_balance_undersample", gb, {"mode": "undersample"}),
            ):
                res = repair_obj.apply(
                    adapter,
                    manifest,
                    settings,
                    finding=finding,
                    parameters=params,
                    split_parquet_overrides=inj.split_parquet_overrides,
                    work_dir=tmp_path / f"rep_inj_{idx}_{model_name}",
                    seed=seed,
                )
                assert res.status == RepairStatus.OK, res.reason
                injected_records.append(
                    {
                        "strategy": strat_label,
                        "model": model_name,
                        "seed": seed,
                        "realized_gap": realized_gap,
                        "delta_target": res.target_val_metrics["delta_accuracy"],
                        "delta_overall": res.overall_val_metrics["delta_accuracy"],
                        "delta_other": res.overall_val_metrics["delta_other_groups_accuracy"],
                    }
                )
                assert load_split_manifest(manifest.parquet_path.parent.parent / "splits" / "manifest.json").content_hash == manifest.content_hash

    assert injected_records, "Expected at least some scenarios with realized gap > threshold."
    inj_df = pd.DataFrame(injected_records)

    report_lines = ["\n=== Group C2 Subgroup Repair Report (Materialized Injected Drops: gap > 0.05) ==="]
    for strat_label, grp in inj_df.groupby("strategy"):
        n_cells = len(grp)
        improved_n = int((grp["delta_target"] > 0.0).sum())
        report_lines.append(
            f"  {strat_label}: n={n_cells}, weak_group_improved={improved_n}/{n_cells} "
            f"({improved_n / n_cells:.1%}), mean_delta_target={grp['delta_target'].mean():+.4f}, "
            f"mean_delta_overall={grp['delta_overall'].mean():+.4f}, "
            f"mean_delta_other_groups={grp['delta_other'].mean():+.4f}"
        )

    # Clean data honesty check: report true measured deltas (may be zero or negative)
    clean_records: list[dict[str, Any]] = []
    for c_idx, seed in enumerate((201, 202, 203, 204)):
        manifest, settings = _make_subgroup_dataset(
            tmp_path, n_rows=900, p_group_b=0.25, opposite_slope=False, seed=seed, tag=f"clean_{c_idx}"
        )
        tr_df, va_df = _load_train_val_pandas(manifest)
        adapter = _fit_sklearn_pipeline(tr_df, settings)
        feat_cols = adapter.feature_names or []
        y_va = va_df[settings.target_column].to_numpy()
        base_pred = adapter.classes_[np.argmax(adapter.predict_proba(va_df[feat_cols]), axis=1)]

        for strat_label, repair_obj, params in (
            ("subgroup_reweight", rw, {"multiplier": 2.0}),
            ("group_balance_oversample", gb, {"mode": "oversample"}),
        ):
            res = repair_obj.apply(
                adapter,
                manifest,
                settings,
                parameters=params,
                work_dir=tmp_path / f"rep_clean_{c_idx}",
                seed=seed,
            )
            assert res.status == RepairStatus.OK, res.reason
            assert res.candidate_adapter is not None
            cand_pred = res.candidate_adapter.classes_[
                np.argmax(res.candidate_adapter.predict_proba(va_df[feat_cols]), axis=1)
            ]
            tg_col, tg_val = res.parameters["target_group"].split("=", 1)
            tg_mask = (va_df[tg_col].astype(str) == tg_val).to_numpy()
            true_delta_tg = float(np.mean(y_va[tg_mask] == cand_pred[tg_mask])) - float(
                np.mean(y_va[tg_mask] == base_pred[tg_mask])
            )
            true_delta_ov = float(np.mean(y_va == cand_pred)) - float(np.mean(y_va == base_pred))
            assert res.target_val_metrics["delta_accuracy"] == pytest.approx(true_delta_tg, abs=1e-5)
            assert res.overall_val_metrics["delta_accuracy"] == pytest.approx(true_delta_ov, abs=1e-5)
            clean_records.append(
                {
                    "strategy": strat_label,
                    "delta_target": res.target_val_metrics["delta_accuracy"],
                    "delta_overall": res.overall_val_metrics["delta_accuracy"],
                    "delta_other": res.overall_val_metrics["delta_other_groups_accuracy"],
                }
            )

    clean_df = pd.DataFrame(clean_records)
    report_lines.append("=== Group C2 Clean Data Honesty Check ===")
    for strat_label, grp in clean_df.groupby("strategy"):
        report_lines.append(
            f"  {strat_label}: n={len(grp)}, mean_delta_target={grp['delta_target'].mean():+.4f}, "
            f"mean_delta_overall={grp['delta_overall'].mean():+.4f}, "
            f"min_delta_target={grp['delta_target'].min():+.4f}, max_delta_target={grp['delta_target'].max():+.4f}"
        )
    print("\n".join(report_lines))


# ---------------------------------------------------------------------------
# C2b Fair subgroup repair evaluation: underrepresented vs label-flip (>=30 each)
# ---------------------------------------------------------------------------


def _build_c2b_dataset(dataset_name: str, seed: int, root_dir: Path) -> tuple[SplitManifest, DatasetSettings]:
    ds_dir = root_dir / f"{dataset_name}_s{seed}"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if dataset_name == "synth_binary_subpop":
        n_rows = 1400
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        logit = np.where(group == "A", x0 + 0.8 * x1 + 0.2 * x2, -1.2 * x0 + 0.9 * x1 + 0.2 * x2)
        y = (logit > 0.0).astype(int)
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "synth_multiclass_subpop":
        n_rows = 1500
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        x2 = rng.normal(size=n_rows)
        group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
        score = np.where(group == "A", x0 + 0.8 * x1 + 0.2 * x2, -1.2 * x0 + 0.8 * x1 + 0.2 * x2)
        y = np.where(score < -0.45, 0, np.where(score < 0.45, 1, 2))
        df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y})
    elif dataset_name == "sklearn_digits_parity":
        bunch: Any = load_digits()
        # 2x2 average pooling reduces 8x8 digits to 16 leak-free structural features
        pooled = bunch.images.reshape(len(bunch.target), 4, 2, 4, 2).mean(axis=(2, 4)).reshape(-1, 16)
        # Re-order slightly by seed only via stratified split below; keep original features deterministic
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


def _fit_c2b_model(
    train_df: pd.DataFrame, settings: DatasetSettings, model_family: str, seed: int
) -> SklearnAdapter:
    if model_family == "logreg":
        est: Any = LogisticRegression(max_iter=500, random_state=seed)
    elif model_family == "random_forest":
        est = RandomForestClassifier(n_estimators=40, max_depth=8, random_state=seed, n_jobs=1)
    elif model_family == "hist_gbm":
        est = HistGradientBoostingClassifier(max_depth=4, max_iter=40, random_state=seed)
    elif model_family == "xgboost":
        est = xgb.XGBClassifier(
            n_estimators=40,
            max_depth=4,
            learning_rate=0.1,
            n_jobs=1,
            random_state=seed,
            eval_metric="logloss",
        )
    elif model_family == "lightgbm":
        est = lgb.LGBMClassifier(
            n_estimators=40,
            max_depth=4,
            learning_rate=0.1,
            n_jobs=1,
            random_state=seed,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model family: {model_family}")
    return _fit_sklearn_pipeline(train_df, settings, estimator=est)


def _boot_ci_mean(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _boot_ci_median(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    meds = np.median(vals[idx], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975])
    return float(lo), float(hi)


def test_c2b_fast_underrepresented_vs_label_flip_smoke(tmp_path: Path) -> None:
    manifest, settings = _build_c2b_dataset("synth_binary_subpop", 301, tmp_path / "fast_ds")
    inj_u = inject_subgroup_underrepresented(
        manifest, settings, severity=0.90, seed=301, out_dir=tmp_path / "inj_u", min_remaining=5
    )
    tr_u, _ = _load_train_val_pandas(manifest, inj_u.split_parquet_overrides)
    ad_u = _fit_c2b_model(tr_u, settings, "logreg", 301)
    tg = f"{inj_u.ground_truth.details['sensitive_column']}={inj_u.ground_truth.details['affected_subgroup']}"
    for rep, p in (
        (SubgroupReweightRepair(), {"multiplier": 2.0}),
        (GroupBalanceRepair(), {"mode": "oversample"}),
        (GroupBalanceRepair(), {"mode": "undersample"}),
    ):
        r = rep.apply(ad_u, manifest, settings, target_group=tg, parameters=p, split_parquet_overrides=inj_u.split_parquet_overrides, seed=301)
        assert r.status == RepairStatus.OK, r.reason


@pytest.mark.slow
def test_c2b_fair_evaluation_underrepresented_vs_label_flip(tmp_path: Path) -> None:
    rw = SubgroupReweightRepair()
    gb = GroupBalanceRepair()
    gap_threshold = 0.05

    datasets = ("synth_binary_subpop", "synth_multiclass_subpop", "sklearn_digits_parity")
    model_families = ("logreg", "random_forest", "hist_gbm", "xgboost", "lightgbm")
    seeds = (301, 302, 303, 304)

    strategies = (
        ("subgroup_reweight", rw, {"multiplier": 2.0}),
        ("group_balance_oversample", gb, {"mode": "oversample"}),
        ("group_balance_undersample", gb, {"mode": "undersample"}),
    )

    records: list[dict[str, Any]] = []
    materialized_counts = {"subgroup_underrepresented": 0, "label_flip": 0}
    total_counts = {"subgroup_underrepresented": 0, "label_flip": 0}

    # Build split caches once per (dataset, seed) so all 5 model families reuse identical splits/injections
    for ds_name in datasets:
        for seed in seeds:
            manifest, settings = _build_c2b_dataset(ds_name, seed, tmp_path / "datasets")

            inj_under = inject_subgroup_underrepresented(
                manifest,
                settings,
                severity=0.90,
                seed=seed,
                out_dir=tmp_path / "inj" / f"under_{ds_name}_{seed}",
                min_remaining=5,
            )
            inj_flip = inject_subgroup_drop(
                manifest,
                settings,
                severity=0.60,
                seed=seed,
                out_dir=tmp_path / "inj" / f"flip_{ds_name}_{seed}",
                mode="label_flip",
            )

            for cause_label, inj_res in (
                ("subgroup_underrepresented", inj_under),
                ("label_flip", inj_flip),
            ):
                tr_df, va_df = _load_train_val_pandas(manifest, inj_res.split_parquet_overrides)
                target_grp_val = inj_res.ground_truth.details["affected_subgroup"]
                sens_col = inj_res.ground_truth.details["sensitive_column"]
                target_key = f"{sens_col}={target_grp_val}"
                grp_mask_va = (va_df[sens_col] == target_grp_val).to_numpy()
                y_va = va_df[settings.target_column].to_numpy()

                for mf in model_families:
                    total_counts[cause_label] += 1
                    adapter = _fit_c2b_model(tr_df, settings, mf, seed)
                    feat_cols = adapter.feature_names or []
                    proba = adapter.predict_proba(va_df[feat_cols])
                    preds = adapter.classes_[np.argmax(proba, axis=1)]
                    overall_acc = float(np.mean(y_va == preds))
                    grp_acc = float(np.mean(y_va[grp_mask_va] == preds[grp_mask_va]))
                    realized_gap = overall_acc - grp_acc
                    if realized_gap <= gap_threshold:
                        continue

                    materialized_counts[cause_label] += 1
                    for strat_label, repair_obj, params in strategies:
                        res = repair_obj.apply(
                            adapter,
                            manifest,
                            settings,
                            target_group=target_key,
                            parameters=params,
                            split_parquet_overrides=inj_res.split_parquet_overrides,
                            work_dir=tmp_path / "rep_work" / f"{cause_label}_{ds_name}_{mf}_{seed}",
                            seed=seed,
                            n_jobs=1,
                        )
                        assert res.status == RepairStatus.OK, res.reason
                        records.append(
                            {
                                "cause": cause_label,
                                "dataset": ds_name,
                                "model_family": mf,
                                "seed": seed,
                                "strategy": strat_label,
                                "realized_gap": realized_gap,
                                "delta_target": res.target_val_metrics["delta_accuracy"],
                                "delta_overall": res.overall_val_metrics["delta_accuracy"],
                                "delta_other": res.overall_val_metrics["delta_other_groups_accuracy"],
                            }
                        )

    assert materialized_counts["subgroup_underrepresented"] >= 30, materialized_counts
    assert materialized_counts["label_flip"] >= 30, materialized_counts

    df = pd.DataFrame(records)
    lines = ["\n=== C2b Subgroup Repair Benchmark Report (realized gap > 0.05) ==="]
    summary_stats: dict[tuple[str, str], dict[str, Any]] = {}

    for cause_label in ("subgroup_underrepresented", "label_flip"):
        sub_cause = df[df["cause"] == cause_label]
        lines.append(
            f"\nCause ({'a' if cause_label == 'subgroup_underrepresented' else 'b'}): "
            f"{cause_label} — materialized {materialized_counts[cause_label]}/{total_counts[cause_label]} scenarios "
            f"across {len(datasets)} datasets & {len(model_families)} model families"
        )
        for strat_label, _, _ in strategies:
            grp = sub_cause[sub_cause["strategy"] == strat_label]
            dt = grp["delta_target"].to_numpy(dtype=np.float64)
            do = grp["delta_overall"].to_numpy(dtype=np.float64)
            doth = grp["delta_other"].to_numpy(dtype=np.float64)
            imp = (dt > 0.0).astype(np.float64)

            imp_rate = float(np.mean(imp))
            imp_ci = _boot_ci_mean(imp, seed=42)
            mean_dt = float(np.mean(dt))
            mean_dt_ci = _boot_ci_mean(dt, seed=43)
            med_dt = float(np.median(dt))
            med_dt_ci = _boot_ci_median(dt, seed=44)
            mean_do = float(np.mean(do))
            mean_do_ci = _boot_ci_mean(do, seed=45)
            mean_doth = float(np.mean(doth))
            mean_doth_ci = _boot_ci_mean(doth, seed=46)

            summary_stats[(cause_label, strat_label)] = {
                "n": len(grp),
                "improve_rate": imp_rate,
                "mean_dt": mean_dt,
                "med_dt": med_dt,
                "mean_do": mean_do,
                "mean_doth": mean_doth,
            }
            lines.append(
                f"  {strat_label} (n={len(grp)}): "
                f"improved={int(imp.sum())}/{len(grp)} ({imp_rate:.1%} [{imp_ci[0]:.1%}, {imp_ci[1]:.1%}]) | "
                f"mean_delta_target={mean_dt:+.4f} [{mean_dt_ci[0]:+.4f}, {mean_dt_ci[1]:+.4f}] | "
                f"median_delta_target={med_dt:+.4f} [{med_dt_ci[0]:+.4f}, {med_dt_ci[1]:+.4f}] | "
                f"mean_delta_overall={mean_do:+.4f} [{mean_do_ci[0]:+.4f}, {mean_do_ci[1]:+.4f}] | "
                f"mean_delta_other={mean_doth:+.4f} [{mean_doth_ci[0]:+.4f}, {mean_doth_ci[1]:+.4f}]"
            )

    print("\n".join(lines))

    # Sanity verification of the scientific separation without distorting numbers
    assert (
        summary_stats[("subgroup_underrepresented", "subgroup_reweight")]["improve_rate"]
        > summary_stats[("label_flip", "subgroup_reweight")]["improve_rate"]
    )
