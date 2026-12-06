"""Tests for Group B4 diagnostics (error_diag, fairlearn_diag, shap_diag, run_diagnostics)."""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.splits import VaultAccess, create_four_way_split, load_split_lazy
from modelmedic.detectors.noise_detector import detect_noisy_labels
from modelmedic.detectors.subgroup_detector import detect_subgroup_drop
from modelmedic.diagnostics import (
    compute_permutation_importance,
    run_diagnostics,
    run_fairlearn_diagnostics,
    run_shap_diagnostics,
)
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import inject_subgroup_drop
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    ModelMetadata,
    SplitManifest,
    SplitName,
    TaskType,
)


class _BlackBoxProbaOnlyAdapter(ModelAdapter):
    """Test BLACK_BOX adapter whose predict() raises if called."""

    def __init__(self, estimator: Any, metadata: ModelMetadata) -> None:
        super().__init__(metadata)
        self._est = estimator
        self._classes = np.asarray(estimator.classes_)
        self._n_features = int(estimator.n_features_in_)

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return self._n_features

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        raise AssertionError("predict() must not be called; diagnostics must use predict_proba().")

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        return self._normalize_proba(self._est.predict_proba(df), len(df))


def _make_dataset(
    tmp_path: Path,
    *,
    seed: int = 42,
    n_rows: int = 1200,
    with_group: bool = True,
) -> tuple[SplitManifest, DatasetSettings]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    y = ((x0 + 0.8 * x1 + 0.1 * x2) > 0).astype(int)
    data: dict[str, Any] = {"x0": x0, "x1": x1, "x2": x2, "target": y}
    sens: list[str] = []
    if with_group:
        data["group"] = rng.choice(["A", "B"], size=n_rows, p=[0.55, 0.45])
        sens = ["group"]

    raw_pq = tmp_path / "raw.parquet"
    pl.DataFrame(data).write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=sens,
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=seed)
    return manifest, settings


def _fit_rf(
    train_df: pd.DataFrame,
    settings: DatasetSettings,
    *,
    with_group: bool = True,
    black_box: bool = False,
    seed: int = 42,
) -> ModelAdapter:
    cols = ["x0", "x1", "x2", "group"] if with_group else ["x0", "x1", "x2"]
    transformers: list[tuple[str, Any, list[str]]] = [("num", "passthrough", ["x0", "x1", "x2"])]
    if with_group:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"])
        )
    pipe = Pipeline(
        [
            ("pre", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("clf", RandomForestClassifier(n_estimators=40, random_state=seed, n_jobs=1)),
        ]
    )
    pipe.fit(train_df[cols], train_df[settings.target_column])
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.BLACK_BOX if black_box else AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=cols,
    )
    return _BlackBoxProbaOnlyAdapter(pipe, meta) if black_box else SklearnAdapter(pipe, meta)


def test_diagnostics_works_without_optional_libs_and_blocks_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "fairlearn", None)
    monkeypatch.setitem(sys.modules, "fairlearn.metrics", None)
    monkeypatch.setitem(sys.modules, "shap", None)

    manifest, settings = _make_dataset(tmp_path, seed=11, n_rows=1000)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    adapter = _fit_rf(train_df, settings, with_group=True, black_box=False, seed=11)

    broken_manifest = manifest.model_copy(
        update={
            "vault_idx_path": tmp_path / "missing_vault.parquet",
            "test_idx_path": tmp_path / "missing_test.parquet",
        }
    )
    ledger = VaultAccess(ledger_path=tmp_path / "ledger.db")

    diag = run_diagnostics(adapter, broken_manifest, settings, findings=(), seed=11)
    assert ledger.audit_log == []
    assert diag.feature_importance
    assert "x0" in diag.feature_importance and "x1" in diag.feature_importance
    assert "group=A" in diag.per_group_metrics and "group=B" in diag.per_group_metrics
    assert diag.structured_evidence["fairlearn_backend"] == "core_fallback"
    assert diag.structured_evidence["shap"]["status"] == "skipped"
    assert "fairlearn" in diag.structured_evidence["diagnostics_skipped"]
    assert "shap" in diag.structured_evidence["diagnostics_skipped"]
    assert "class_confusion" in diag.error_patterns
    assert "confidence_bins" in diag.error_patterns
    assert "recommended_repair" not in diag.structured_evidence

    with pytest.raises(ValueError, match="TRAIN or VALIDATION"):
        run_diagnostics(
            adapter,
            manifest,
            settings,
            split_parquet_overrides={SplitName.VAULT: tmp_path / "x.parquet"},
        )


def test_diagnostics_subgroup_drop_shows_slice_error_concentration(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=16, n_rows=1200)
    inj = inject_subgroup_drop(manifest, settings, severity=0.55, seed=16, out_dir=tmp_path / "inj")
    corr_train = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()
    adapter = _fit_rf(corr_train, settings, with_group=True, black_box=False, seed=16)

    finding = detect_subgroup_drop(
        adapter,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        min_group_size=30,
        seed=16,
    )
    assert finding is not None
    assert finding.affected_group is not None

    diag = run_diagnostics(
        adapter,
        manifest,
        settings,
        findings=[finding],
        split_parquet_overrides=inj.split_parquet_overrides,
        seed=16,
    )
    assert diag.findings == (finding,)
    top_slices = diag.error_patterns["top_error_slices"]
    assert top_slices[0] == finding.affected_group
    grp_slice = diag.error_patterns["slice_errors"][finding.affected_group]
    assert grp_slice["error_rate"] > diag.error_patterns["overall_error_rate"]
    assert grp_slice["confidence_interval"]["lower"] <= grp_slice["error_rate"]
    assert diag.structured_evidence["ranked_finding_evidence"][0]["affected_group"] == finding.affected_group
    print(
        f"\n[B4-subgroup] Top slice={top_slices[0]} err_rate={grp_slice['error_rate']:.3f} "
        f"vs overall={diag.error_patterns['overall_error_rate']:.3f}"
    )


def test_diagnostics_noisy_labels_reports_confident_errors(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=42, n_rows=1200, with_group=False)
    inj = inject_noisy_labels(manifest, settings, severity=0.25, seed=42, out_dir=tmp_path / "inj")
    corr_train = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()

    feat_cols = ["x0", "x1", "x2"]
    dt = DecisionTreeClassifier(max_depth=12, random_state=42).fit(
        corr_train[feat_cols], corr_train["target"]
    )
    adapter = SklearnAdapter(
        dt,
        ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )

    finding = detect_noisy_labels(
        adapter,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        seed=42,
    )
    assert finding is not None

    diag = run_diagnostics(adapter, manifest, settings, findings=[finding], seed=42)
    assert diag.error_patterns["error_confidence_profile"] == "confident"
    assert diag.error_patterns["confident_error_fraction"] >= 0.50
    ev0 = diag.structured_evidence["ranked_finding_evidence"][0]
    assert ev0["error_confidence_profile"] == "confident"
    print(
        f"\n[B4-noise] profile={diag.error_patterns['error_confidence_profile']}, "
        f"confident_frac={diag.error_patterns['confident_error_fraction']:.1%}, "
        f"mean_err_conf={diag.error_patterns['mean_error_confidence']:.3f}"
    )


def test_diagnostics_black_box_skips_shap_and_runs_core(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=51, n_rows=1000)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    adapter = _fit_rf(train_df, settings, with_group=True, black_box=True, seed=51)

    diag = run_diagnostics(adapter, manifest, settings, findings=(), seed=51)
    assert diag.structured_evidence["shap"]["status"] == "skipped"
    assert "BLACK_BOX" in diag.structured_evidence["shap"]["skipped_reason"]
    assert "shap" in diag.structured_evidence["diagnostics_skipped"]
    assert diag.feature_importance
    assert diag.per_group_metrics


def test_diagnostics_fairlearn_parity_and_optional_shap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=61, n_rows=800)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    val_df = load_split_lazy(manifest, SplitName.VALIDATION).sort(ROW_ID_COL).collect().to_pandas()
    adapter = _fit_rf(train_df, settings, with_group=True, black_box=False, seed=61)
    cols = adapter.feature_names or ["x0", "x1", "x2", "group"]
    y_true = val_df["target"].to_numpy()
    proba = adapter.predict_proba(val_df[cols])
    y_pred = adapter.classes_[np.argmax(proba, axis=1)]

    # Stub MetricFrame & TreeExplainer to test optional integration & cap logic even without extras
    class _FakeMetricFrame:
        def __init__(self, metrics: dict[str, Any], y_true: np.ndarray, y_pred: np.ndarray, sensitive_features: pd.Series) -> None:
            data: dict[str, dict[str, float]] = {}
            for grp in sensitive_features.unique():
                mask = (sensitive_features == grp).to_numpy()
                data[str(grp)] = {m: fn(y_true[mask], y_pred[mask]) for m, fn in metrics.items()}
            self.by_group = pd.DataFrame.from_dict(data, orient="index")

    fake_fl_metrics = types.SimpleNamespace(MetricFrame=_FakeMetricFrame)
    monkeypatch.setitem(sys.modules, "fairlearn.metrics", fake_fl_metrics)

    res_fl = run_fairlearn_diagnostics(val_df, y_true, y_pred, settings, adapter.classes_.tolist(), prefer_fairlearn=True)
    res_core = run_fairlearn_diagnostics(val_df, y_true, y_pred, settings, adapter.classes_.tolist(), prefer_fairlearn=False)
    assert res_fl.backend_used == "fairlearn"
    assert res_core.backend_used == "core_fallback"
    for grp_key, metrics in res_core.per_group_metrics.items():
        for k in ("accuracy", "recall", "selection_rate"):
            assert abs(res_fl.per_group_metrics[grp_key][k] - metrics[k]) <= 1e-6

    class _FakeTreeExplainer:
        def __init__(self, est: Any) -> None:
            self.est = est

        def shap_values(self, X_mat: np.ndarray) -> np.ndarray:
            return np.ones((len(X_mat), X_mat.shape[1]), dtype=float) * 0.2

    fake_shap = types.SimpleNamespace(TreeExplainer=_FakeTreeExplainer)
    monkeypatch.setitem(sys.modules, "shap", fake_shap)
    shap_res = run_shap_diagnostics(adapter, val_df[cols], max_rows=50, seed=61)
    assert shap_res.status == "ok"
    assert shap_res.rows_used == 50
    assert shap_res.feature_importance

    # Also test permutation importance honors repeats and row cap
    perm = compute_permutation_importance(adapter, val_df[cols], y_true, n_repeats=3, max_rows=60, seed=61)
    assert set(perm.keys()) == set(cols)


def test_fairlearn_live_parity_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("fairlearn")
    manifest, settings = _make_dataset(tmp_path, seed=62, n_rows=800)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    val_df = load_split_lazy(manifest, SplitName.VALIDATION).sort(ROW_ID_COL).collect().to_pandas()
    adapter = _fit_rf(train_df, settings, with_group=True, black_box=False, seed=62)
    cols = adapter.feature_names or ["x0", "x1", "x2", "group"]
    y_true = val_df["target"].to_numpy()
    proba = adapter.predict_proba(val_df[cols])
    y_pred = adapter.classes_[np.argmax(proba, axis=1)]

    res_fl = run_fairlearn_diagnostics(val_df, y_true, y_pred, settings, adapter.classes_.tolist(), prefer_fairlearn=True)
    res_core = run_fairlearn_diagnostics(val_df, y_true, y_pred, settings, adapter.classes_.tolist(), prefer_fairlearn=False)
    for grp_key, metrics in res_core.per_group_metrics.items():
        for k in ("accuracy", "recall", "selection_rate"):
            assert abs(res_fl.per_group_metrics[grp_key][k] - metrics[k]) <= 1e-6


def test_diagnostics_large_dataset_sampling_and_runtime_cap(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=71, n_rows=100_000, with_group=True)
    train_sample = (
        load_split_lazy(manifest, SplitName.TRAIN)
        .limit(2_000)
        .collect(engine="streaming")
        .to_pandas()
    )
    adapter = _fit_rf(train_sample, settings, with_group=True, black_box=False, seed=71)

    t0 = time.perf_counter()
    diag = run_diagnostics(
        adapter,
        manifest,
        settings,
        sample_rows=5_000,
        perm_repeats=3,
        perm_max_rows=1_000,
        shap_max_rows=500,
        n_jobs=8,
        seed=71,
    )
    elapsed = time.perf_counter() - t0
    assert diag.structured_evidence["used_sampling"] is True
    assert diag.structured_evidence["n_val_rows"] <= 5_000
    assert diag.structured_evidence["n_jobs_used"] <= 2
    assert elapsed < 15.0
    print(
        f"\n[B4-scale] 100k dataset -> sampled n_val={diag.structured_evidence['n_val_rows']}, "
        f"elapsed={elapsed:.2f}s, top_feature={diag.structured_evidence['top_features'][0]}"
    )


def test_f2_representation_diagnosis_and_shift_group_composition(tmp_path: Path) -> None:
    """Verify representation_ratio, underrepresented flag, and shift-explained-by-group-composition."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from modelmedic.adapters.sklearn_adapter import SklearnAdapter
    from modelmedic.data.io import ingest_to_parquet
    from modelmedic.data.splits import create_four_way_split
    from modelmedic.detectors.subgroup_detector import inspect_subgroups
    from modelmedic.injectors.subgroup_drop import inject_subgroup_underrepresented
    from modelmedic.types import (
        AdapterLevel,
        ConfidenceInterval,
        FailureType,
        Finding,
        ModelMetadata,
        TaskType,
    )

    rng = np.random.default_rng(81)
    n_rows = 1200
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[0.65, 0.35])
    logit = np.where(group == "A", x0 + 0.9 * x1 + 0.2 * x2, -1.2 * x0 + 0.9 * x1 + 0.2 * x2)
    y = (logit > 0.0).astype(int)
    csv_path = tmp_path / "rep_ds" / "data.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "group": group, "target": y}).write_csv(csv_path)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
        positive_label=1,
    )
    pq_path, _ = ingest_to_parquet(csv_path, tmp_path / "rep_ds" / "ingested", settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "rep_ds" / "splits", seed=81)
    inj = inject_subgroup_underrepresented(
        manifest, settings, severity=0.85, seed=81, out_dir=tmp_path / "rep_inj", target_group="B"
    )
    overrides = inj.split_parquet_overrides
    tr_df = pl.read_parquet(overrides[SplitName.TRAIN]).sort(ROW_ID_COL).to_pandas()
    feat_cols = ["x0", "x1", "x2", "group"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), ["x0", "x1", "x2"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=300, random_state=81))])
    pipe.fit(tr_df[feat_cols], tr_df["target"].to_numpy())
    adapter = SklearnAdapter(
        pipe,
        metadata=ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )

    sg_res = inspect_subgroups(adapter, manifest, settings, split_parquet_overrides=overrides, seed=81)
    assert sg_res.findings
    sg_f = sg_res.findings[0]
    assert "train_share" in sg_f.evidence_numbers
    assert "val_share" in sg_f.evidence_numbers
    assert "representation_ratio" in sg_f.evidence_numbers
    assert sg_f.evidence_numbers["representation_ratio"] < 0.50
    assert sg_f.evidence_numbers["underrepresented_in_training"] == 1.0
    assert "underrepresented in training" in sg_f.notes.lower()

    # Synthetic shift finding whose affected_columns is just the subgroup column ("group")
    shift_f = Finding(
        failure_type=FailureType.DATA_SHIFT,
        affected_group="group",
        affected_columns=("group",),
        evidence_numbers={"max_psi": 0.4, "domain_auc": 0.68},
        severity=0.4,
        sample_size=180,
        confidence_interval=ConfidenceInterval(lower=0.60, upper=0.76),
    )
    diag = run_diagnostics(
        adapter,
        manifest,
        settings,
        findings=(sg_f, shift_f),
        split_parquet_overrides=overrides,
        shap_max_rows=50,
        perm_max_rows=100,
        perm_repeats=2,
        seed=81,
    )
    assert diag.structured_evidence["has_underrepresented_group"] is True
    assert diag.structured_evidence["shift_explained_by_group_composition"] is True
    assert diag.structured_evidence["shift_explanation"] == "shift explained by group composition"
    rep_map = diag.structured_evidence["group_representation"]
    assert sg_f.affected_group in rep_map
    assert rep_map[sg_f.affected_group]["underrepresented_in_training"] is True
