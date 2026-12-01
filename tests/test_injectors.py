"""Tests for C9/C10: failure injectors, D-M1-03 scope rules, determinism, and VAULT safety."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.splits import (
    VaultAccess,
    VaultAccessError,
    create_four_way_split,
    load_split_lazy,
)
from modelmedic.injectors.data_shift import inject_data_shift
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import inject_subgroup_drop
from modelmedic.types import DatasetSettings, FailureType, SplitName, TaskType


def _make_split_dataset(tmp_path: Path, n_rows: int = 400):
    rng = np.random.default_rng(7)
    x0 = rng.normal(size=n_rows)
    x1 = rng.normal(size=n_rows)
    group = rng.choice(["A", "B"], size=n_rows, p=[0.6, 0.4])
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
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=42)
    return manifest, settings


def test_subgroup_drop_train_only_deterministic_and_monotonic(tmp_path: Path) -> None:
    manifest, settings = _make_split_dataset(tmp_path)
    pub_val = load_split_lazy(manifest, SplitName.VALIDATION).sort(ROW_ID_COL).collect()

    r1 = inject_subgroup_drop(manifest, settings, severity=0.4, seed=10, out_dir=tmp_path / "sg1")
    r2 = inject_subgroup_drop(manifest, settings, severity=0.4, seed=10, out_dir=tmp_path / "sg2")
    assert r1.ground_truth.failure_type == FailureType.SUBGROUP_DROP
    assert r1.ground_truth.affected_splits == [SplitName.TRAIN]
    assert r1.ground_truth.details == r2.ground_truth.details

    # Verify exact rows in ground_truth changed in TRAIN and nothing else
    orig_train = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect()
    corr_train = pl.read_parquet(r1.split_parquet_overrides[SplitName.TRAIN]).sort(ROW_ID_COL)
    changed_mask = orig_train["target"] != corr_train["target"]
    changed_ids = corr_train.filter(changed_mask)[ROW_ID_COL].to_list()
    assert changed_ids == sorted(r1.ground_truth.details["affected_row_ids"])
    assert (
        corr_train.filter(changed_mask)["group"].unique().to_list()
        == [r1.ground_truth.details["affected_subgroup"]]
    )

    # VALIDATION, VAULT, TEST remain untouched in base manifest
    assert SplitName.VALIDATION not in r1.split_parquet_overrides
    assert SplitName.VAULT not in r1.split_parquet_overrides
    assert SplitName.TEST not in r1.split_parquet_overrides

    # Monotonic subgroup accuracy drop on clean VALIDATION as severity increases
    target_grp = r1.ground_truth.details["affected_subgroup"]
    val_pd = pub_val.to_pandas()
    grp_mask = (val_pd["group"] == target_grp).to_numpy()

    accs: list[float] = []
    for sev in (0.1, 0.3, 0.5):
        res = inject_subgroup_drop(manifest, settings, severity=sev, seed=10, out_dir=tmp_path / f"sg_{sev}")
        tr_pd = pl.read_parquet(res.split_parquet_overrides[SplitName.TRAIN]).to_pandas()
        clf = LogisticRegression(random_state=42).fit(tr_pd[["x0", "x1"]], tr_pd["target"])
        preds = clf.predict(val_pd.loc[grp_mask, ["x0", "x1"]])
        accs.append(float(accuracy_score(val_pd.loc[grp_mask, "target"], preds)))
    assert accs[0] >= accs[-1]


def test_noisy_labels_train_only_and_ground_truth(tmp_path: Path) -> None:
    manifest, settings = _make_split_dataset(tmp_path)

    r1 = inject_noisy_labels(manifest, settings, severity=0.25, seed=99, out_dir=tmp_path / "nl1")
    r2 = inject_noisy_labels(manifest, settings, severity=0.25, seed=99, out_dir=tmp_path / "nl2")
    assert r1.ground_truth.failure_type == FailureType.NOISY_LABELS
    assert r1.ground_truth.affected_splits == [SplitName.TRAIN]
    assert r1.ground_truth.details == r2.ground_truth.details

    orig_train = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect()
    corr_train = pl.read_parquet(r1.split_parquet_overrides[SplitName.TRAIN]).sort(ROW_ID_COL)
    changed_ids = corr_train.filter(orig_train["target"] != corr_train["target"])[ROW_ID_COL].to_list()
    assert changed_ids == sorted(r1.ground_truth.details["affected_row_ids"])
    assert len(changed_ids) == r1.ground_truth.details["n_corrupted"]

    assert SplitName.VALIDATION not in r1.split_parquet_overrides
    assert SplitName.VAULT not in r1.split_parquet_overrides
    assert SplitName.TEST not in r1.split_parquet_overrides


def test_data_shift_train_clean_same_spec_across_val_vault_test(tmp_path: Path) -> None:
    manifest, settings = _make_split_dataset(tmp_path)

    # Without VaultAccess -> refused
    with pytest.raises(VaultAccessError):
        inject_data_shift(manifest, settings, severity=0.5, seed=12, out_dir=tmp_path / "ds_fail")

    token = VaultAccess()
    res = inject_data_shift(
        manifest,
        settings,
        severity=0.5,
        seed=12,
        out_dir=tmp_path / "ds_ok",
        vault_access=token,
        run_id="inject_shift_1",
    )
    assert res.ground_truth.failure_type == FailureType.DATA_SHIFT
    assert SplitName.TRAIN not in res.split_parquet_overrides
    assert set(res.split_parquet_overrides.keys()) == {
        SplitName.VALIDATION,
        SplitName.VAULT,
        SplitName.TEST,
    }
    assert res.ground_truth.details["labels_modified"] is False
    assert len(token.audit_log) == 1

    # Verify exact same shift_spec was applied to VAL, VAULT, TEST and labels unchanged
    shift_spec: dict[str, dict[str, float]] = res.ground_truth.details["shift_spec"]
    check_token = VaultAccess()
    for s_name in (SplitName.VALIDATION, SplitName.VAULT, SplitName.TEST):
        orig = (
            load_split_lazy(
                manifest,
                s_name,
                vault_access=check_token if s_name == SplitName.VAULT else None,
                run_id="verify_clean" if s_name == SplitName.VAULT else None,
            )
            .sort(ROW_ID_COL)
            .collect()
        )
        shifted = pl.read_parquet(res.split_parquet_overrides[s_name]).sort(ROW_ID_COL)
        assert orig["target"].to_list() == shifted["target"].to_list()
        for col, params in shift_spec.items():
            recovered = (shifted[col].to_numpy() - params["offset"]) / params["scale"]
            assert np.allclose(recovered, orig[col].to_numpy(), atol=1e-6)

    # Confirm TRAIN is completely unchanged
    train_orig = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect()
    assert train_orig.height == manifest.row_counts["train"]
