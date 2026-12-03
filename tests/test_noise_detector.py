"""Tests for Group B2 noise_detector (OOF confident learning, TRAIN-only, rates)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modelmedic.adapters.base import ModelAdapter
from modelmedic.adapters.sklearn_adapter import SklearnAdapter
from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.splits import (
    VaultAccess,
    create_four_way_split,
    load_split_lazy,
    to_public_manifest,
)
from modelmedic.detectors.noise_detector import (
    LOWER_CONFIDENCE_MARKER,
    detect_noisy_labels,
    inspect_noisy_labels,
)
from modelmedic.injectors.noisy_labels import inject_noisy_labels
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
    """Test BLACK_BOX adapter whose predict()/fit() fail if called."""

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
        raise AssertionError("predict() must not be called; noise detector uses predict_proba().")

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        return self._normalize_proba(self._est.predict_proba(df), len(df))


def _make_dataset(
    tmp_path: Path,
    *,
    seed: int = 42,
    n_rows: int = 1200,
    multiclass: bool = False,
) -> tuple[SplitManifest, DatasetSettings]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)

    if multiclass:
        score = x0 + 0.8 * x1 + 0.4 * x2
        y = np.where(score < -0.5, 0, np.where(score < 0.5, 1, 2))
    else:
        y = ((x0 + 0.8 * x1 + 0.3 * x2) > 0).astype(int)

    df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "target": y})
    raw_pq = tmp_path / "raw.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=[],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=seed)
    return manifest, settings


def _fit_hgb(
    train_df: pd.DataFrame,
    settings: DatasetSettings,
    *,
    seed: int = 42,
    black_box: bool = False,
) -> ModelAdapter:
    feat_cols = ["x0", "x1", "x2"]
    clf = HistGradientBoostingClassifier(max_depth=4, max_iter=40, random_state=seed)
    clf.fit(train_df[feat_cols], train_df[settings.target_column])
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.BLACK_BOX if black_box else AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        feature_names=feat_cols,
    )
    if black_box:
        return _BlackBoxProbaOnlyAdapter(clf, meta)
    return SklearnAdapter(clf, meta)


def test_noise_detector_never_reads_vault_or_test_and_preserves_adapter(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=11, n_rows=800)
    train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
    feat_cols = ["x0", "x1", "x2"]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=11))])
    pipe.fit(train_df[feat_cols], train_df["target"])
    orig_coef = pipe.named_steps["clf"].coef_.copy()
    adapter = SklearnAdapter(
        pipe,
        ModelMetadata(
            model_family="sklearn",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            feature_names=feat_cols,
        ),
    )

    vault_free_manifest = manifest.model_copy(
        update={
            "vault_idx_path": tmp_path / "missing_vault.parquet",
            "test_idx_path": tmp_path / "missing_test.parquet",
        }
    )
    ledger = VaultAccess(ledger_path=tmp_path / "ledger.db")
    pub = to_public_manifest(manifest)

    res_a = detect_noisy_labels(adapter, vault_free_manifest, settings, seed=11)
    res_b = detect_noisy_labels(adapter, pub, settings, seed=11)
    assert res_a is None and res_b is None
    assert ledger.audit_log == []
    assert np.allclose(pipe.named_steps["clf"].coef_, orig_coef)

    with pytest.raises(ValueError, match="TRAIN or VALIDATION"):
        detect_noisy_labels(
            adapter,
            manifest,
            settings,
            split_parquet_overrides={SplitName.VAULT: tmp_path / "x.parquet"},
        )
    with pytest.raises(ValueError, match="TRAIN or VALIDATION"):
        detect_noisy_labels(
            adapter,
            manifest,
            settings,
            split_parquet_overrides={SplitName.TEST: tmp_path / "x.parquet"},
        )


def test_noise_detector_black_box_marker_multiclass_and_caps(tmp_path: Path) -> None:
    manifest, settings = _make_dataset(tmp_path, seed=31, n_rows=1200, multiclass=True)
    inj = inject_noisy_labels(manifest, settings, severity=0.20, seed=31, out_dir=tmp_path / "inj")
    corr_train = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()

    # Black-box adapter marks lower confidence and uses predict_proba only
    bb_adapter = _fit_hgb(corr_train, settings, seed=31, black_box=True)
    bb_report = inspect_noisy_labels(
        bb_adapter,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        max_suspects=25,
        n_jobs=8,
        seed=31,
    )
    assert bb_report.lower_confidence is True
    assert bb_report.confidence_note == LOWER_CONFIDENCE_MARKER
    assert bb_report.k_folds_used == 0
    assert bb_report.n_jobs_used <= 2
    assert len(bb_report.suspect_row_ids) <= 25
    assert set(bb_report.per_class_rates.keys()) == {"0", "1", "2"}
    if bb_report.finding is not None:
        assert LOWER_CONFIDENCE_MARKER in bb_report.finding.notes
        assert len(bb_report.finding.suspect_row_ids) <= 25

    # Refittable multiclass adapter with tight sample_rows via sampler & suspect cap
    ref_adapter = _fit_hgb(corr_train, settings, seed=31, black_box=False)
    ref_report = inspect_noisy_labels(
        ref_adapter,
        manifest,
        settings,
        split_parquet_overrides=inj.split_parquet_overrides,
        max_suspects=15,
        sample_rows=500,
        k_folds=5,
        seed=31,
    )
    assert ref_report.lower_confidence is False
    assert ref_report.k_folds_used == 5
    assert ref_report.used_sampling is True
    assert ref_report.n_train_rows <= 500
    assert ref_report.finding is not None
    assert ref_report.finding.failure_type == FailureType.NOISY_LABELS
    assert len(ref_report.finding.suspect_row_ids) == 15
    assert set(ref_report.finding.per_class_rates.keys()) == {"0", "1", "2"}

    # Non-override SplitManifest sampling path via data.sampler + memory_limit_mb ceiling
    sampled_manifest_report = inspect_noisy_labels(
        ref_adapter,
        manifest,
        settings,
        memory_limit_mb=4,
        k_folds=3,
        seed=31,
    )
    assert sampled_manifest_report.used_sampling is True
    assert sampled_manifest_report.n_train_rows <= 500


def test_noise_detector_levels_detection_rate_error_and_top_k_precision(tmp_path: Path) -> None:
    noise_levels = [0.05, 0.10, 0.20, 0.30]
    seeds = [101, 102]
    detected = 0
    total = 0
    abs_errors: list[float] = []
    precisions: list[float] = []
    level_summaries: list[str] = []

    for level in noise_levels:
        level_ests: list[float] = []
        level_trues: list[float] = []
        level_precs: list[float] = []
        for seed in seeds:
            total += 1
            sc_dir = tmp_path / f"lvl_{level}_{seed}"
            manifest, settings = _make_dataset(sc_dir, seed=seed, n_rows=1400, multiclass=(seed % 2 == 0))
            inj = inject_noisy_labels(
                manifest, settings, severity=level, seed=seed, out_dir=sc_dir / "inj"
            )
            corr_train = pl.read_parquet(inj.split_parquet_overrides[SplitName.TRAIN]).to_pandas()
            adapter = _fit_hgb(corr_train, settings, seed=seed, black_box=False)

            report = inspect_noisy_labels(
                adapter,
                manifest,
                settings,
                split_parquet_overrides=inj.split_parquet_overrides,
                k_folds=5,
                noise_rate_threshold=0.025,
                max_suspects=1000,
                seed=seed,
            )
            true_rate = float(inj.ground_truth.details["actual_noise_rate"])
            gt_ids = set(inj.ground_truth.details["affected_row_ids"])
            if report.finding is not None:
                detected += 1

            abs_err = abs(report.estimated_noise_rate - true_rate)
            abs_errors.append(abs_err)
            level_ests.append(report.estimated_noise_rate)
            level_trues.append(true_rate)

            top_k = max(1, min(len(report.suspect_row_ids), len(gt_ids)))
            if report.suspect_row_ids:
                hits = sum(1 for rid in report.suspect_row_ids[:top_k] if rid in gt_ids)
                prec = hits / top_k
            else:
                prec = 0.0
            precisions.append(prec)
            level_precs.append(prec)

        level_summaries.append(
            f"{level:.0%}: est={np.mean(level_ests):.3f} vs true={np.mean(level_trues):.3f}, prec={np.mean(level_precs):.1%}"
        )

    det_rate = detected / total
    mae = float(np.mean(abs_errors))
    mean_prec = float(np.mean(precisions))
    print(
        f"\n[B2] Noisy-label detection rate: {detected}/{total} ({det_rate:.1%}), "
        f"rate MAE={mae:.4f}, mean top-K precision={mean_prec:.1%}"
    )
    print("[B2] By noise level: " + " | ".join(level_summaries))
    assert det_rate == 1.0
    assert mae <= 0.04
    assert mean_prec >= 0.70


def test_noise_detector_false_positive_rate_across_20_clean_seeds(tmp_path: Path) -> None:
    n_seeds = 20
    false_positives = 0
    for seed in range(300, 300 + n_seeds):
        sc_dir = tmp_path / f"clean_{seed}"
        manifest, settings = _make_dataset(
            sc_dir, seed=seed, n_rows=1200, multiclass=(seed % 2 == 0)
        )
        train_df = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect().to_pandas()
        adapter = _fit_hgb(train_df, settings, seed=seed, black_box=False)

        finding = detect_noisy_labels(
            adapter,
            manifest,
            settings,
            k_folds=5,
            noise_rate_threshold=0.025,
            seed=seed,
        )
        if finding is not None:
            false_positives += 1

    fp_rate = false_positives / n_seeds
    print(f"\n[B2] Clean data false-positive rate (20 seeds): {false_positives}/{n_seeds} ({fp_rate:.1%})")
    assert fp_rate <= 0.05
