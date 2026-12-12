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


def test_b1b_numeric_sensitive_column_binning_detects_low_income_drop(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_rows = 1600
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    income = rng.uniform(10.0, 110.0, size=n_rows)
    y = ((x0 + 0.8 * x1) > 0).astype(int)

    raw_pq = tmp_path / "raw_num.parquet"
    pl.DataFrame({"x0": x0, "x1": x1, "income": income, "target": y}).write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["income"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ing_num", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "spl_num", seed=77)

    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    q25 = float(np.quantile(train_df["income"], 0.25))
    low_mask = train_df["income"] <= q25
    # Flip 60% of labels in low-income quartile in TRAIN only
    flip_idx = rng.choice(np.flatnonzero(low_mask), size=int(0.60 * np.sum(low_mask)), replace=False)
    train_df.loc[flip_idx, "target"] = 1 - train_df.loc[flip_idx, "target"]

    feat_cols = ["x0", "x1", "income"]
    clf = RandomForestClassifier(n_estimators=50, random_state=77, n_jobs=1).fit(
        train_df[feat_cols], train_df["target"]
    )
    adapter = SklearnAdapter(
        clf,
        ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )

    report = inspect_subgroups(adapter, manifest, settings, n_bins=4, min_group_size=30, seed=77)
    assert "income" in report.binned_columns
    assert len(report.group_evaluations) == 4
    assert report.primary_finding is not None
    assert report.primary_finding.affected_group is not None
    assert report.primary_finding.affected_group.startswith("income=q1")
    print(
        f"\n[B1b-numeric] Detected={report.primary_finding.affected_group}, "
        f"gap={report.primary_finding.evidence_numbers['metric_gap']:.3f}"
    )


def test_b1b_small_weak_group_beyond_20_found_and_pairwise_capped(tmp_path: Path) -> None:
    rng = np.random.default_rng(88)
    # Top 24 groups ~4.0-4.4% each (~50-55 val rows); g24_weak ~3.1% (~35-42 val rows >= 30, outside top 20 by size)
    weights = np.array([4.4] * 20 + [4.0, 4.0, 4.0, 4.0, 3.1], dtype=float)
    n_rows = 9000
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    y = ((x0 + 0.8 * x1) > 0).astype(int)
    probs = weights / weights.sum()
    groups = [f"g{i:02d}" for i in range(24)] + ["g24_weak"]
    region = rng.choice(groups, size=n_rows, p=probs)
    tier = rng.choice(["T1", "T2"], size=n_rows, p=[0.5, 0.5])

    raw_pq = tmp_path / "raw_25.parquet"
    pl.DataFrame({"x0": x0, "x1": x1, "region": region, "tier": tier, "target": y}).write_parquet(
        raw_pq
    )
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["region"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ing_25", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "spl_25", seed=88)

    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    weak_pos = np.flatnonzero(train_df["region"] == "g24_weak")
    flip_pos = rng.choice(weak_pos, size=int(0.75 * len(weak_pos)), replace=False)
    train_df.loc[flip_pos, "target"] = 1 - train_df.loc[flip_pos, "target"]

    feat_cols = ["x0", "x1", "region", "tier"]
    pre = ColumnTransformer(
        [
            ("num", "passthrough", ["x0", "x1"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region", "tier"]),
        ],
        remainder="drop",
    )
    pipe = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=40, random_state=88, n_jobs=1))])
    pipe.fit(train_df[feat_cols], train_df["target"])
    adapter = SklearnAdapter(
        pipe,
        ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )

    rep = inspect_subgroups(
        adapter, manifest, settings, min_group_size=30, max_groups=20, seed=88
    )
    assert rep.n_groups_eligible == 25
    assert rep.n_groups_tested == 20
    assert rep.n_groups_dropped_by_cap == 5
    assert rep.primary_finding is not None
    assert rep.primary_finding.affected_group == "region=g24_weak"
    assert rep.primary_finding.evidence_numbers["n_groups_eligible"] == 25.0
    assert rep.primary_finding.evidence_numbers["n_groups_tested"] == 20.0
    assert rep.primary_finding.evidence_numbers["n_groups_dropped_by_cap"] == 5.0
    assert rep.bootstrap_resamples_used == 2000
    assert rep.primary_finding.evidence_numbers["bootstrap_resamples_used"] == 2000.0
    print(
        f"\n[B1b-cap20] Found small weak group={rep.primary_finding.affected_group}, "
        f"val_size={rep.primary_finding.sample_size}, eligible={rep.n_groups_eligible}, "
        f"tested={rep.n_groups_tested}, dropped_by_cap={rep.n_groups_dropped_by_cap}"
    )

    # Also test optional pairwise mode stays capped at detector_max_groups
    pair_settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["region", "tier"],
        task_type=TaskType.CLASSIFICATION,
    )
    rep_pair = inspect_subgroups(
        adapter,
        manifest,
        pair_settings,
        min_group_size=30,
        max_groups=20,
        pairwise=True,
        seed=88,
    )
    assert rep_pair.n_groups_tested == 20
    assert rep_pair.n_groups_dropped_by_cap >= 1


def test_b1b_bonferroni_uses_all_30_eligible_groups_when_capped_at_10(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_rows = 6000
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    groups = [f"g{i:02d}" for i in range(30)]
    seg = rng.choice(groups, size=n_rows)
    y = ((x0 + 0.8 * x1) > 0).astype(int)

    raw_pq = tmp_path / "raw_30.parquet"
    pl.DataFrame({"x0": x0, "x1": x1, "seg": seg, "target": y}).write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["seg"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ing_30", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "spl_30", seed=99)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()

    feat_cols = ["x0", "x1", "seg"]
    pre = ColumnTransformer(
        [
            ("num", "passthrough", ["x0", "x1"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["seg"]),
        ],
        remainder="drop",
    )
    pipe = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=30, random_state=99, n_jobs=1))])
    pipe.fit(train_df[feat_cols], train_df["target"])
    adapter = _wrap_adapter(pipe, feat_cols, black_box=False)

    rep = inspect_subgroups(
        adapter,
        manifest,
        settings,
        min_group_size=15,
        max_groups=10,
        confidence_level=0.95,
        seed=99,
    )
    assert rep.n_groups_eligible == 30
    assert rep.n_groups_tested == 10
    assert rep.n_groups_dropped_by_cap == 20
    tested_levels = [
        ev.confidence_interval.level
        for ev in rep.group_evaluations.values()
        if ev.status in {"ok", "flagged"} and ev.confidence_interval is not None
    ]
    assert len(tested_levels) == 10
    expected_level = 1.0 - 0.05 / 30
    for lvl in tested_levels:
        assert lvl == pytest.approx(expected_level)


def _wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def _run_b1b_clean_fp(
    tmp_path: Path, n_seeds: int, min_capped: int, *, emit_artifact: bool = False
) -> None:
    false_positives = 0
    capped_runs = 0
    trials: list[dict[str, Any]] = []
    for seed in range(600, 600 + n_seeds):
        sc_dir = tmp_path / f"b1b_clean_{seed}"
        sc_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        n_rows = 4000
        x0 = rng.normal(size=n_rows)
        x1 = rng.normal(size=n_rows)
        income = rng.uniform(10.0, 110.0, size=n_rows)
        group = rng.choice(["A", "B", "C", "D"], size=n_rows, p=[0.25, 0.25, 0.25, 0.25])
        y = ((x0 + 0.8 * x1) > 0).astype(int)

        raw_pq = sc_dir / "raw.parquet"
        pl.DataFrame({"x0": x0, "x1": x1, "income": income, "group": group, "target": y}).write_parquet(
            raw_pq
        )
        settings = DatasetSettings(
            target_column="target",
            sensitive_columns=["income", "group"],
            task_type=TaskType.CLASSIFICATION,
        )
        pq_path, _ = ingest_to_parquet(raw_pq, sc_dir / "ing", settings=settings)
        manifest = create_four_way_split(pq_path, settings, sc_dir / "spl", seed=seed)
        train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()

        feat_cols = ["x0", "x1", "income", "group"]
        pre = ColumnTransformer(
            [
                ("num", "passthrough", ["x0", "x1", "income"]),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["group"]),
            ],
            remainder="drop",
        )
        pipe = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=40, random_state=seed, n_jobs=1))])
        pipe.fit(train_df[feat_cols], train_df["target"])
        adapter = _wrap_adapter(pipe, feat_cols, black_box=(seed % 2 == 0))

        rep = inspect_subgroups(
            adapter,
            manifest,
            settings,
            min_group_size=30,
            max_groups=20,
            n_bins=4,
            pairwise=True,
            gap_threshold=0.05,
            seed=seed,
        )
        flagged = rep.primary_finding is not None
        if rep.n_groups_dropped_by_cap > 0:
            capped_runs += 1
        if flagged:
            false_positives += 1
        trials.append({
            "seed": int(seed),
            "black_box": bool(seed % 2 == 0),
            "flagged": flagged,
            "n_groups_dropped_by_cap": int(rep.n_groups_dropped_by_cap),
            "bootstrap_resamples_used": int(rep.bootstrap_resamples_used),
        })

    fp_rate = false_positives / n_seeds
    ci_low, ci_high = _wilson_interval(false_positives, n_seeds)
    print(
        f"\n[B1b-clean-50] FP rate={false_positives}/{n_seeds} ({fp_rate:.1%}), "
        f"95% Wilson CI=[{ci_low:.1%}, {ci_high:.1%}], cap_active_runs={capped_runs}/{n_seeds}"
    )
    assert capped_runs >= min_capped
    assert fp_rate <= 0.15

    if emit_artifact:
        from modelmedic.benchmark.calibration_artifacts import write_calibration_artifact

        write_calibration_artifact(
            "d1_subgroup_b1b_clean_fp",
            categories={
                "clean_fp": {
                    "count": int(false_positives),
                    "total": int(n_seeds),
                    "rate": round(float(fp_rate), 6),
                },
                "cap_active": {
                    "count": int(capped_runs),
                    "total": int(n_seeds),
                },
            },
            trials=trials,
            settings={
                "min_group_size": 30,
                "max_groups": 20,
                "n_bins": 4,
                "pairwise": True,
                "gap_threshold": 0.05,
                "verifier_bootstrap_resamples": 200,
                "n_seeds": int(n_seeds),
            },
        )


def test_b1b_clean_false_positive_rate_binned_and_capped_smoke(tmp_path: Path) -> None:
    _run_b1b_clean_fp(tmp_path, n_seeds=6, min_capped=5)


@pytest.mark.slow
def test_b1b_clean_false_positive_rate_binned_and_capped_over_50_seeds(tmp_path: Path) -> None:
    _run_b1b_clean_fp(tmp_path, n_seeds=50, min_capped=40, emit_artifact=True)


def test_b1b_bootstrap_resolution_stable_across_seeds_with_40_eligible_groups(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(123)
    n_rows = 8000
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    groups = [f"g{i:02d}" for i in range(40)]
    seg = rng.choice(groups, size=n_rows)
    y = ((x0 + 0.8 * x1) > 0).astype(int)

    raw_pq = tmp_path / "raw_40.parquet"
    pl.DataFrame({"x0": x0, "x1": x1, "seg": seg, "target": y}).write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=["seg"],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ing_40", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "spl_40", seed=123)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()

    feat_cols = ["x0", "x1", "seg"]
    pre = ColumnTransformer(
        [
            ("num", "passthrough", ["x0", "x1"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["seg"]),
        ],
        remainder="drop",
    )
    pipe = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=30, random_state=123, n_jobs=1))])
    pipe.fit(train_df[feat_cols], train_df["target"])
    adapter = _wrap_adapter(pipe, feat_cols, black_box=False)

    rep1 = inspect_subgroups(
        adapter, manifest, settings, min_group_size=15, max_groups=20, seed=101
    )
    rep2 = inspect_subgroups(
        adapter, manifest, settings, min_group_size=15, max_groups=20, seed=202
    )
    assert rep1.n_groups_eligible == 40
    assert rep1.bootstrap_resamples_used > 200
    assert rep1.bootstrap_resamples_used == 2000

    diffs: list[float] = []
    for k, ev1 in rep1.group_evaluations.items():
        if ev1.status in {"ok", "flagged"} and ev1.confidence_interval is not None:
            ev2 = rep2.group_evaluations[k]
            assert ev2.confidence_interval is not None
            diffs.append(abs(ev1.confidence_interval.lower - ev2.confidence_interval.lower))
    max_diff = max(diffs)
    print(
        f"\n[B1b-boot-res] 40 eligible groups -> resamples={rep1.bootstrap_resamples_used}, "
        f"max CI lower-bound diff across 2 seeds={max_diff:.4f}"
    )
    assert len(diffs) == 20
    assert max_diff <= 0.04
