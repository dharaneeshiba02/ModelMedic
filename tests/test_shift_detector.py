"""Tests for Group B3 shift_detector (TRAIN vs VALIDATION features, rates at small & large n)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from modelmedic.data.io import ingest_to_parquet
from modelmedic.data.splits import (
    VaultAccess,
    create_four_way_split,
    to_public_manifest,
)
from modelmedic.detectors.shift_detector import (
    detect_data_shift,
    inspect_data_shift,
)
from modelmedic.injectors.base import load_public_split, write_split_override
from modelmedic.injectors.data_shift import inject_data_shift
from modelmedic.types import (
    DatasetSettings,
    FailureType,
    SplitManifest,
    SplitName,
    TaskType,
)


def _make_mixed_dataset(
    tmp_path: Path,
    *,
    seed: int = 42,
    n_rows: int = 1000,
    with_categorical: bool = True,
) -> tuple[SplitManifest, DatasetSettings]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    x2 = rng.normal(size=n_rows)
    data: dict[str, object] = {"x0": x0, "x1": x1, "x2": x2}
    if with_categorical:
        data["city"] = rng.choice(["north", "south", "east"], size=n_rows, p=[0.4, 0.35, 0.25])
    data["target"] = ((x0 + 0.7 * x1) > 0).astype(int)

    raw_pq = tmp_path / "raw.parquet"
    pl.DataFrame(data).write_parquet(raw_pq)
    settings = DatasetSettings(
        target_column="target",
        sensitive_columns=[],
        task_type=TaskType.CLASSIFICATION,
    )
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=seed)
    return manifest, settings


def test_shift_detector_vault_safe_and_label_prior_separate_from_verdict(tmp_path: Path) -> None:
    manifest, settings = _make_mixed_dataset(tmp_path, seed=11, n_rows=1000)
    pub = to_public_manifest(manifest)

    # Corrupt ONLY target labels in VALIDATION to trigger a label-prior change while features stay clean
    val_df = load_public_split(pub, SplitName.VALIDATION).to_pandas()
    val_df["target"] = 1
    val_override = write_split_override(pl.from_pandas(val_df), tmp_path / "ov", "val_prior.parquet")

    broken_manifest = manifest.model_copy(
        update={
            "vault_idx_path": tmp_path / "missing_vault.parquet",
            "test_idx_path": tmp_path / "missing_test.parquet",
        }
    )
    ledger = VaultAccess(ledger_path=tmp_path / "ledger.db")

    res = inspect_data_shift(
        broken_manifest,
        settings,
        split_parquet_overrides={SplitName.VALIDATION: val_override},
        seed=11,
    )
    assert res.label_prior_changed is True
    assert "Label prior shifted" in res.label_prior_note
    assert res.finding is None
    assert res.shifted_features == ()
    assert 0.40 <= res.domain_auc <= 0.60
    assert ledger.audit_log == []
    assert detect_data_shift(pub, settings, seed=11) is None


def test_shift_detector_unseen_category_missing_rate_and_single_feature_localization(
    tmp_path: Path,
) -> None:
    # 1. Unseen category in VALIDATION only
    m_cat, s_cat = _make_mixed_dataset(tmp_path / "cat", seed=21, n_rows=1200, with_categorical=True)
    val_cat = load_public_split(to_public_manifest(m_cat), SplitName.VALIDATION).to_pandas()
    rng = np.random.default_rng(21)
    unseen_mask = rng.random(len(val_cat)) < 0.20
    val_cat.loc[unseen_mask, "city"] = "unseen_metro"
    ov_cat = write_split_override(pl.from_pandas(val_cat), tmp_path / "cat_ov", "val_cat.parquet")
    rep_cat = inspect_data_shift(
        m_cat, s_cat, split_parquet_overrides={SplitName.VALIDATION: ov_cat}, seed=21
    )
    assert rep_cat.finding is not None
    assert rep_cat.shifted_features == ("city",)
    assert "unseen_metro" in rep_cat.feature_reports["city"].unseen_categories
    assert rep_cat.feature_reports["city"].unseen_rate >= 0.15

    # 2. Missing rate jump on single numeric column x2 only
    m_miss, s_miss = _make_mixed_dataset(
        tmp_path / "miss", seed=22, n_rows=1200, with_categorical=False
    )
    val_miss = load_public_split(to_public_manifest(m_miss), SplitName.VALIDATION).to_pandas()
    val_miss.loc[: int(0.25 * len(val_miss)), "x2"] = np.nan
    ov_miss = write_split_override(
        pl.from_pandas(val_miss), tmp_path / "miss_ov", "val_miss.parquet"
    )
    rep_miss = inspect_data_shift(
        m_miss, s_miss, split_parquet_overrides={SplitName.VALIDATION: ov_miss}, seed=22
    )
    assert rep_miss.finding is not None
    assert rep_miss.shifted_features == ("x2",)
    assert rep_miss.feature_reports["x2"].missing_rate_gap >= 0.20

    # 3. Numeric shift strictly localized to one feature (x1)
    m_one, s_one = _make_mixed_dataset(tmp_path / "one", seed=23, n_rows=1200, with_categorical=True)
    val_one = load_public_split(to_public_manifest(m_one), SplitName.VALIDATION).to_pandas()
    val_one["x1"] = val_one["x1"] + 1.5
    ov_one = write_split_override(pl.from_pandas(val_one), tmp_path / "one_ov", "val_one.parquet")
    rep_one = inspect_data_shift(
        m_one, s_one, split_parquet_overrides={SplitName.VALIDATION: ov_one}, seed=23
    )
    assert rep_one.finding is not None
    assert rep_one.finding.failure_type == FailureType.DATA_SHIFT
    assert rep_one.shifted_features == ("x1",)
    assert rep_one.domain_auc >= 0.70
    assert list(rep_one.domain_feature_importances.keys())[0] == "x1"


def test_shift_detector_injected_magnitudes_detection_precision_and_recall(tmp_path: Path) -> None:
    # Small, medium, and large shift magnitudes across multiple seeds
    configs = [
        ("small", 0.30, 101),
        ("small", 0.30, 102),
        ("medium", 0.55, 103),
        ("medium", 0.55, 104),
        ("large", 0.85, 105),
        ("large", 0.85, 106),
    ]
    detected = 0
    precisions: list[float] = []
    recalls: list[float] = []

    for idx, (label, sev, seed) in enumerate(configs):
        sc_dir = tmp_path / f"inj_{label}_{idx}"
        manifest, settings = _make_mixed_dataset(
            sc_dir, seed=seed, n_rows=1600, with_categorical=False
        )
        inj = inject_data_shift(manifest, settings, severity=sev, seed=seed, out_dir=sc_dir / "inj")
        report = inspect_data_shift(
            manifest,
            settings,
            split_parquet_overrides=inj.split_parquet_overrides,
            seed=seed,
        )
        if report.finding is not None:
            detected += 1

        true_cols = set(inj.ground_truth.details["shifted_columns"])
        pred_cols = set(report.shifted_features)
        prec = len(pred_cols & true_cols) / len(pred_cols) if pred_cols else 0.0
        rec = len(pred_cols & true_cols) / len(true_cols) if true_cols else 0.0
        precisions.append(prec)
        recalls.append(rec)

    det_rate = detected / len(configs)
    mean_prec = float(np.mean(precisions))
    mean_rec = float(np.mean(recalls))
    print(
        f"\n[B3] Data-shift detection rate (small/medium/large): {detected}/{len(configs)} "
        f"({det_rate:.1%}), feature precision={mean_prec:.1%}, feature recall={mean_rec:.1%}"
    )
    assert det_rate == 1.0
    assert mean_prec >= 0.90
    assert mean_rec >= 0.90


def _run_clean_fp_check(tmp_path: Path, n_seeds: int) -> None:
    # Small n = 1,000 rows across n_seeds
    fp_small = 0
    for seed in range(400, 400 + n_seeds):
        sc_dir = tmp_path / f"small_{seed}"
        manifest, settings = _make_mixed_dataset(
            sc_dir, seed=seed, n_rows=1000, with_categorical=(seed % 2 == 0)
        )
        if detect_data_shift(manifest, settings, seed=seed) is not None:
            fp_small += 1

    # Large n = 100,000 rows across n_seeds using the sampler & resource limits
    fp_large = 0
    saw_sampling = False
    for seed in range(500, 500 + n_seeds):
        sc_dir = tmp_path / f"large_{seed}"
        manifest, settings = _make_mixed_dataset(
            sc_dir, seed=seed, n_rows=100_000, with_categorical=False
        )
        res = inspect_data_shift(
            manifest,
            settings,
            sample_rows=10_000,
            memory_limit_mb=500,
            n_jobs=8,
            seed=seed,
        )
        saw_sampling = saw_sampling or res.used_sampling
        assert res.n_jobs_used <= 2
        if res.finding is not None:
            fp_large += 1

    assert saw_sampling is True
    fp_rate_small = fp_small / n_seeds
    fp_rate_large = fp_large / n_seeds
    print(
        f"\n[B3] Clean data FP rate — small n=1,000: {fp_small}/{n_seeds} ({fp_rate_small:.1%}) "
        f"| large n=100,000 (sampled): {fp_large}/{n_seeds} ({fp_rate_large:.1%})"
    )
    assert fp_rate_small <= 0.05
    assert fp_rate_large <= 0.05


def test_shift_detector_clean_false_positives_small_and_large_n(tmp_path: Path) -> None:
    _run_clean_fp_check(tmp_path, n_seeds=4)


@pytest.mark.slow
def test_shift_detector_clean_false_positives_20_seeds_slow(tmp_path: Path) -> None:
    _run_clean_fp_check(tmp_path, n_seeds=20)
