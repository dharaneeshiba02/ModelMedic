"""Tests for Group B1 subgroup_detector (TRAIN/VALIDATION only, binary/multiclass, rates)."""

from __future__ import annotations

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

from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.splits import (
    VaultAccess,
    create_four_way_split,
    load_split_lazy,
    to_public_manifest,
)
from modelmedic.detectors.subgroup_detector import (
    detect_subgroup_drop,
    inspect_subgroups,
)
from modelmedic.injectors.subgroup_drop import inject_subgroup_drop
from modelmedic.types import (
    AdapterLevel,
    DatasetSettings,
    FailureType,
    ModelMetadata,
    SplitManifest,
    SplitName,
    TaskType,
)


class _BlackBoxProbaOnlyAdapter(ModelAdapter):
    """Test BLACK_BOX adapter whose predict() fails if called (proves predict_proba-only)."""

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
        raise AssertionError("predict() must not be called; subgroup detector must use predict_proba().")

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        return self._normalize_proba(self._est.predict_proba(df), len(df))


def _make_dataset(
    tmp_path: Path,
    *,
    seed: int = 42,
    n_rows: int = 1000,
    multiclass: bool = False,
    tiny_group: bool = False,
) -> tuple[SplitManifest, DatasetSettings]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    if tiny_group:
        group = rng.choice(["A", "B", "tiny"], size=n_rows, p=[0.50, 0.45, 0.05])
    else:
        group = rng.choice(["A", "B"], size=n_rows, p=[0.55, 0.45])

    if multiclass:
        score = x0 + 0.8 * x1
        y = np.where(score < -0.45, 0, np.where(score < 0.45, 1, 2))
    else:
        y = ((x0 + 0.8 * x1) > 0).astype(int)

    df = pl.DataFrame({"x0": x0, "x1": x1, "group": group, "target": y})
    raw_pq = tmp_path / "raw.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["group"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=seed)
    return manifest, settings


def _fit_tree_pipeline(
    train_df: pd.DataFrame,
    settings: DatasetSettings,
    *,
    seed: int = 42,
    include_group: bool = True,
) -> tuple[Pipeline, list[str]]:
    feat_cols = ["x0", "x1", "group"] if include_group else ["x0", "x1"]
    transformers: list[tuple[str, Any, list[str]]] = [("num", "passthrough", ["x0", "x1"])]
    if include_group:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"])
        )
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(train_df[feat_cols], train_df[settings.target_column])
    return pipe, feat_cols


def _wrap_adapter(
    pipe: Pipeline,
    feat_cols: list[str],
    *,
    black_box: bool,
) -> ModelAdapter:
    level = AdapterLevel.BLACK_BOX if black_box else AdapterLevel.REFITTABLE
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=level,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    if black_box:
        return _BlackBoxProbaOnlyAdapter(pipe, meta)
    return SklearnAdapter(pipe, meta)


def test_subgroup_detector_never_reads_vault_or_test(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=11, n_rows=800)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    pipe, feat_cols = _fit_tree_pipeline(train_df, settings, seed=11)
    adapter = _wrap_adapter(pipe, feat_cols, black_box=True)

    # Remove VAULT and TEST index paths in a tampered manifest copy to prove neither is touched
    vault_free_manifest = manifest.model_copy(
        update={
            "vault_idx_path": tmp_path / "missing_vault.parquet",
            "test_idx_path": tmp_path / "missing_test.parquet",
        }
    )
    ledger = VaultAccess(ledger_path=tmp_path / "ledger.db")
    pub = to_public_manifest(manifest)

    res_a = detect_subgroup_drop(adapter, vault_free_manifest, settings, seed=11)
    res_b = detect_subgroup_drop(adapter, pub, settings, seed=11)
    assert res_a is None and res_b is None
    assert ledger.audit_log == []

    with pytest.raises(ValueError, match="TRAIN or VALIDATION"):
        detect_subgroup_drop(
            adapter,
            manifest,
            settings,
            split_parquet_overrides={SplitName.VAULT: tmp_path / "x.parquet"},
        )
    with pytest.raises(ValueError, match="TRAIN or VALIDATION"):
        detect_subgroup_drop(
            adapter,
            manifest,
            settings,
            split_parquet_overrides={SplitName.TEST: tmp_path / "x.parquet"},
        )


def test_too_small_group_never_flagged_even_with_zero_accuracy(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=7, n_rows=800, tiny_group=True)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    # Corrupt every 'tiny' row in TRAIN so accuracy on 'tiny' collapses in VALIDATION
    corrupt = train_df.copy()
    tiny_mask = corrupt["group"] == "tiny"
    corrupt.loc[tiny_mask, "target"] = 1 - corrupt.loc[tiny_mask, "target"]

    pipe, feat_cols = _fit_tree_pipeline(corrupt, settings, seed=7)
    adapter = _wrap_adapter(pipe, feat_cols, black_box=False)

    report = inspect_subgroups(adapter, manifest, settings, min_group_size=30, seed=7)
    assert report.too_small_groups.get("group=tiny") == "too small to judge"
    assert report.group_evaluations["group=tiny"].status == "too small to judge"
    assert report.group_evaluations["group=tiny"].val_size < 30
    assert all(f.affected_group != "group=tiny" for f in report.findings)
    assert detect_subgroup_drop(adapter, manifest, settings, min_group_size=30, seed=7) is None


@pytest.mark.parametrize(("multiclass", "black_box"), [(False, False), (True, True)])
def test_subgroup_detector_binary_and_multiclass_refittable_and_blackbox(
    tmp_path: Path, multiclass: bool, black_box: bool
) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=101, n_rows=1200, multiclass=multiclass)
    inj = inject_subgroup_drop(manifest, settings, severity=0.55, seed=101, out_dir=tmp_path / "inj")
    corr_train = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()

    pipe, feat_cols = _fit_tree_pipeline(corr_train, settings, seed=101)
    adapter = _wrap_adapter(pipe, feat_cols, black_box=black_box)

    finding = detect_subgroup_drop(
        adapter,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        min_group_size=30,
        gap_threshold=0.05,
        seed=101,
    )
    assert finding is not None
    assert finding.failure_type == FailureType.SUBGROUP_DROP
    assert finding.affected_group == f"group={inj.ground_truth.details['affected_subgroup']}"
    assert finding.confidence_interval.lower > 0.0
    assert finding.evidence_numbers["metric_gap"] > 0.05
    assert finding.sample_size >= 30
    assert "accuracy" in finding.notes.lower()


def test_subgroup_detector_detection_rate_on_injector_scenarios(tmp_path: Path) -> None:
    scenarios = [
        (seed, sev, idx % 2 == 1, idx % 3 == 0)
        for idx, (seed, sev) in enumerate(
            [
                (10, 0.50),
                (12, 0.55),
                (14, 0.50),
                (16, 0.55),
                (18, 0.50),
                (20, 0.55),
                (22, 0.60),
                (24, 0.55),
            ]
        )
    ]
    detected = 0
    localized = 0
    for idx, (seed, sev, mc, bb) in enumerate(scenarios):
        sc_dir = tmp_path / f"sc_{idx}"
        manifest, settings = _make_dataset(sc_dir, seed=seed, n_rows=1200, multiclass=mc)
        inj = inject_subgroup_drop(
            manifest, settings, severity=sev, seed=seed, out_dir=sc_dir / "inj"
        )
        corr_train = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()
        pipe, feat_cols = _fit_tree_pipeline(corr_train, settings, seed=seed)
        adapter = _wrap_adapter(pipe, feat_cols, black_box=bb)

        finding = detect_subgroup_drop(
            adapter,
            manifest,
            settings,
            split_parquet_overrides=inj.split_parquet_overrides,
            min_group_size=30,
            gap_threshold=0.05,
            seed=seed,
        )
        if finding is not None:
            detected += 1
            expected_group = f"group={inj.ground_truth.details['affected_subgroup']}"
            if finding.affected_group == expected_group:
                localized += 1

    detection_rate = detected / len(scenarios)
    print(f"\n[B1] Subgroup injector detection rate: {detected}/{len(scenarios)} ({detection_rate:.1%}), localized={localized}/{len(scenarios)}")
    assert detection_rate >= 0.875


def test_subgroup_detector_false_positive_rate_across_20_clean_seeds(tmp_path: Path) -> None:
    n_seeds = 20
    false_positives = 0
    for seed in range(200, 200 + n_seeds):
        sc_dir = tmp_path / f"clean_{seed}"
        manifest, settings = _make_dataset(sc_dir, seed=seed, n_rows=1000, multiclass=(seed % 2 == 0))
        train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
        pipe, feat_cols = _fit_tree_pipeline(train_df, settings, seed=seed)
        adapter = _wrap_adapter(pipe, feat_cols, black_box=(seed % 3 == 0))

        finding = detect_subgroup_drop(
            adapter,
            manifest,
            settings,
            min_group_size=30,
            gap_threshold=0.05,
            seed=seed,
        )
        if finding is not None:
            false_positives += 1

    fp_rate = false_positives / n_seeds
    print(f"\n[B1] Clean data false-positive rate (20 seeds): {false_positives}/{n_seeds} ({fp_rate:.1%})")
    assert fp_rate <= 0.10


def test_subgroup_detector_sampling_flag_when_above_sample_rows(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=55, n_rows=1200)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    pipe, feat_cols = _fit_tree_pipeline(train_df, settings, seed=55)
    adapter = _wrap_adapter(pipe, feat_cols, black_box=False)

    # Validation has ~180 rows; cap sample_rows at 100 to exercise stratified sampling path
    report = inspect_subgroups(
        adapter, manifest, settings, min_group_size=20, sample_rows=100, seed=55
    )
    assert report.used_sampling is True
    assert int(report.overall_metrics["n_val_rows"]) <= 100
