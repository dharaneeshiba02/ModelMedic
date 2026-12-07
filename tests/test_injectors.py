"""Tests for C9/C10: failure injectors, D-M1-03 scope rules, determinism, and VAULT safety."""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from modelmedic.data.io import ROW_ID_COL, ingest_to_parquet
from modelmedic.data.splits import (
    VaultAccess,
    VaultAlreadyUsedError,
    create_four_way_split,
    load_split_lazy,
    load_split_manifest,
)
from modelmedic.injectors.data_shift import (
    _apply_shift_spec,
    inject_data_shift,
    inject_data_shift_tilt,
)
from modelmedic.injectors.noisy_labels import (
    inject_noisy_labels,
    inject_noisy_labels_asymmetric,
)
from modelmedic.injectors.subgroup_drop import (
    inject_subgroup_drop,
    inject_subgroup_underrepresented,
)
from modelmedic.types import DatasetSettings, FailureType, SplitName, TaskType


def _make_split_dataset(tmp_path: Path, n_rows: int = 400):
    tmp_path.mkdir(parents=True, exist_ok=True)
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

    res = inject_data_shift(
        manifest,
        settings,
        severity=0.5,
        seed=12,
        out_dir=tmp_path / "ds_ok",
        scenario_id="sc_01",
    )
    assert res.ground_truth.failure_type == FailureType.DATA_SHIFT
    assert SplitName.TRAIN not in res.split_parquet_overrides
    assert set(res.split_parquet_overrides.keys()) == {
        SplitName.VALIDATION,
        SplitName.VAULT,
        SplitName.TEST,
    }
    assert res.ground_truth.details["labels_modified"] is False

    # Scenario build used 'scenario_build:sc_01' with purpose='data_shift_injection',
    # so a subsequent Verifier read with a new run_id succeeds.
    verifier_token = VaultAccess()
    assert any(
        e.run_id == "scenario_build:sc_01" and e.purpose == "data_shift_injection"
        for e in verifier_token.audit_log
    )
    vault_read = load_split_lazy(
        manifest,
        SplitName.VAULT,
        vault_access=verifier_token,
        run_id="verifier_run_1",
    ).collect()
    assert vault_read.height == manifest.row_counts["vault"]

    # Verify exact same shift_spec was applied to VAL, VAULT, TEST and labels unchanged
    shift_spec: dict[str, dict[str, float]] = res.ground_truth.details["shift_spec"]
    for idx_run, s_name in enumerate((SplitName.VALIDATION, SplitName.VAULT, SplitName.TEST)):
        orig = (
            load_split_lazy(
                manifest,
                s_name,
                vault_access=VaultAccess() if s_name == SplitName.VAULT else None,
                run_id=f"verify_clean_{idx_run}" if s_name == SplitName.VAULT else None,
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


def test_injectors_do_not_modify_original_manifest_or_parquet(tmp_path: Path) -> None:
    manifest, settings = _make_split_dataset(tmp_path)
    inject_subgroup_drop(manifest, settings, severity=0.3, seed=1, out_dir=tmp_path / "o1")
    inject_subgroup_underrepresented(manifest, settings, severity=0.6, seed=4, out_dir=tmp_path / "o1b")
    inject_noisy_labels(manifest, settings, severity=0.2, seed=2, out_dir=tmp_path / "o2")
    inject_noisy_labels_asymmetric(manifest, settings, severity=0.2, seed=5, out_dir=tmp_path / "o2b")
    inject_data_shift(manifest, settings, severity=0.4, seed=3, out_dir=tmp_path / "o3", scenario_id="o3")
    inject_data_shift_tilt(manifest, settings, severity=0.4, seed=6, out_dir=tmp_path / "o3b", scenario_id="o3b")

    # Original manifest hash & all 4 index files still verify cleanly
    verified = load_split_manifest(tmp_path / "splits" / "manifest.json")
    assert verified.content_hash == manifest.content_hash


def test_data_shift_spec_independent_of_vault_rows(tmp_path: Path) -> None:
    manifest1, settings = _make_split_dataset(tmp_path / "d1")
    res1 = inject_data_shift(
        manifest1, settings, severity=0.5, seed=12, out_dir=tmp_path / "out1", scenario_id="v1"
    )

    # Create a second dataset identical on TRAIN, but with VAULT features scaled by 100x
    vault_ids = set(pl.read_parquet(manifest1.vault_idx_path)[ROW_ID_COL].to_list())
    df_base = pl.read_parquet(manifest1.parquet_path)
    df_mod = df_base.with_columns(
        pl.when(pl.col(ROW_ID_COL).is_in(list(vault_ids)))
        .then(pl.col("x0") * 100.0 + 50.0)
        .otherwise(pl.col("x0"))
        .alias("x0"),
        pl.when(pl.col(ROW_ID_COL).is_in(list(vault_ids)))
        .then(pl.col("x1") * -50.0)
        .otherwise(pl.col("x1"))
        .alias("x1"),
    )
    mod_pq = tmp_path / "d2" / "mod.parquet"
    mod_pq.parent.mkdir(parents=True, exist_ok=True)
    df_mod.write_parquet(mod_pq)
    manifest2 = create_four_way_split(mod_pq, settings, tmp_path / "d2" / "splits", seed=42)

    res2 = inject_data_shift(
        manifest2, settings, severity=0.5, seed=12, out_dir=tmp_path / "out2", scenario_id="v2"
    )
    assert res1.ground_truth.details["shift_spec"] == res2.ground_truth.details["shift_spec"]


def test_no_vault_access_in_injectors_source() -> None:
    inj_dir = Path(__file__).resolve().parents[1] / "src" / "modelmedic" / "injectors"
    for py_file in inj_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "VaultAccess" not in text, f"VaultAccess found in {py_file.name}"


def test_data_shift_rerunnable_while_verifier_stays_single_use(tmp_path: Path) -> None:
    manifest, settings = _make_split_dataset(tmp_path)
    out_dir = tmp_path / "ds_rerun"

    # Re-running inject_data_shift with identical seed, out_dir, and scenario_id succeeds twice
    inject_data_shift(manifest, settings, severity=0.5, seed=12, out_dir=out_dir, scenario_id="same_id")
    inject_data_shift(manifest, settings, severity=0.5, seed=12, out_dir=out_dir, scenario_id="same_id")

    token = VaultAccess()
    build_entries = [e for e in token.audit_log if e.run_id == "scenario_build:same_id"]
    assert len(build_entries) == 2

    # Verifier read for a given run_id remains strictly single-use
    load_split_lazy(manifest, SplitName.VAULT, vault_access=token, run_id="verify_once").collect()
    with pytest.raises(VaultAlreadyUsedError):
        load_split_lazy(manifest, SplitName.VAULT, vault_access=token, run_id="verify_once").collect()


def test_vault_feature_callbacks_preserve_previous_outputs_and_label_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import modelmedic.injectors.data_shift as data_shift_module

    manifest, settings = _make_split_dataset(tmp_path / "compat", n_rows=600)
    vault_before = (
        pl.scan_parquet(manifest.parquet_path)
        .join(
            pl.scan_parquet(manifest.index_path_for(SplitName.VAULT)),
            on=ROW_ID_COL,
            how="inner",
        )
        .collect(engine="streaming")
    )
    old_callback_orders: dict[str, list[float]] = {}
    original_apply = data_shift_module.apply_vault_feature_transform

    def capture_feature_order(*args: Any, **kwargs: Any) -> tuple[SplitName, Path]:
        transform_fn = kwargs["transform_fn"]
        scenario_id = kwargs["scenario_id"]

        def capture_transform(
            features: pl.DataFrame,
        ) -> tuple[pl.DataFrame, list[int]]:
            old_callback_orders[scenario_id] = features["x0"].to_list()
            return transform_fn(features)

        kwargs["transform_fn"] = capture_transform
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(
        data_shift_module, "apply_vault_feature_transform", capture_feature_order
    )

    def previous_order(scenario_id: str) -> pl.DataFrame:
        order = pl.DataFrame(
            {
                "x0": old_callback_orders[scenario_id],
                "_callback_order": range(len(old_callback_orders[scenario_id])),
            }
        )
        ordered = vault_before.join(order, on="x0", how="inner").sort("_callback_order")
        assert ordered.height == vault_before.height
        return ordered.drop("_callback_order")

    mean_result = inject_data_shift(
        manifest,
        settings,
        severity=0.4,
        seed=31,
        out_dir=tmp_path / "mean_scale",
        scenario_id="feature_callback_mean_scale",
    )
    mean_spec = mean_result.ground_truth.details["shift_spec"]
    mean_expected = _apply_shift_spec(previous_order("feature_callback_mean_scale"), mean_spec)
    mean_actual = pl.read_parquet(mean_result.split_parquet_overrides[SplitName.VAULT])

    tilt_result = inject_data_shift_tilt(
        manifest,
        settings,
        severity=0.4,
        seed=37,
        out_dir=tmp_path / "tilt",
        scenario_id="feature_callback_tilt",
    )
    tilt_spec = tilt_result.ground_truth.details["tilt_spec"]
    # Keep the pre-refactor VAULT transform here as the compatibility oracle.
    legacy_tilt_input = previous_order("feature_callback_tilt")
    n_rows = legacy_tilt_input.height
    feature = str(tilt_spec["feature"])
    standardized = np.where(
        np.isfinite(legacy_tilt_input[feature].to_numpy().astype(np.float64)),
        (legacy_tilt_input[feature].to_numpy().astype(np.float64) - float(tilt_spec["train_mean"]))
        / float(tilt_spec["train_std"]),
        0.0,
    )
    logits = float(tilt_spec["beta"]) * np.clip(standardized, -4.0, 4.0)
    logits -= float(np.max(logits))
    weights = np.exp(logits)
    weight_sum = float(np.sum(weights))
    probabilities = (
        weights / weight_sum
        if weight_sum > 0.0 and np.isfinite(weight_sum)
        else np.full(n_rows, 1.0 / n_rows)
    )
    n_keep = max(1, min(n_rows, round(float(tilt_spec["keep_fraction"]) * n_rows)))
    rng = np.random.default_rng(int(tilt_spec["seed"]) + 202)
    chosen_positions = rng.choice(n_rows, size=n_keep, replace=False, p=probabilities)
    chosen_positions.sort()
    tilt_expected = legacy_tilt_input[chosen_positions.tolist()].sort(ROW_ID_COL)
    tilt_actual = pl.read_parquet(tilt_result.split_parquet_overrides[SplitName.VAULT])

    for name, actual, expected in (
        ("mean_scale", mean_actual, mean_expected),
        ("tilt", tilt_actual, tilt_expected),
    ):
        assert actual.columns == expected.columns
        assert actual.schema == expected.schema
        assert actual.equals(expected), name
        for column in (ROW_ID_COL, "x0", "x1", "target"):
            assert actual[column].to_numpy().tobytes() == expected[column].to_numpy().tobytes()
        assert actual["group"].to_list() == expected["group"].to_list()


def test_subgroup_underrepresented_train_only_labels_intact_and_vault_independent(
    tmp_path: Path,
) -> None:
    manifest, settings = _make_split_dataset(tmp_path / "base", n_rows=500)

    r1 = inject_subgroup_drop(
        manifest,
        settings,
        severity=0.75,
        seed=15,
        out_dir=tmp_path / "u1",
        mode="subgroup_underrepresented",
    )
    r2 = inject_subgroup_underrepresented(
        manifest, settings, severity=0.75, seed=15, out_dir=tmp_path / "u2"
    )
    assert r1.ground_truth.failure_type == FailureType.SUBGROUP_DROP
    assert r1.ground_truth.affected_splits == [SplitName.TRAIN]
    assert r1.ground_truth.details == r2.ground_truth.details
    assert r1.ground_truth.details["mode"] == "subgroup_underrepresented"
    assert r1.ground_truth.details["labels_modified"] is False
    assert 0.0 < r1.ground_truth.details["fraction_removed"] <= 1.0

    # Only TRAIN has an override; VAL, VAULT, TEST remain clean
    assert set(r1.split_parquet_overrides.keys()) == {SplitName.TRAIN}

    orig_train = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect()
    kept_train = pl.read_parquet(r1.split_parquet_overrides[SplitName.TRAIN]).sort(ROW_ID_COL)
    removed_ids = set(r1.ground_truth.details["removed_row_ids"])
    assert len(removed_ids) == r1.ground_truth.details["n_removed"]

    orig_ids = set(orig_train[ROW_ID_COL].to_list())
    kept_ids = set(kept_train[ROW_ID_COL].to_list())
    assert orig_ids - kept_ids == removed_ids

    # Every kept row has identical labels and features to original TRAIN
    expected_kept = orig_train.filter(~pl.col(ROW_ID_COL).is_in(list(removed_ids))).sort(ROW_ID_COL)
    assert kept_train["target"].to_list() == expected_kept["target"].to_list()
    assert kept_train["group"].to_list() == expected_kept["group"].to_list()

    # Removed rows belong strictly to the chosen affected_subgroup
    removed_rows = orig_train.filter(pl.col(ROW_ID_COL).is_in(list(removed_ids)))
    assert removed_rows["group"].unique().to_list() == [
        r1.ground_truth.details["affected_subgroup"]
    ]

    # Manifest content hash still verifies cleanly
    assert load_split_manifest(tmp_path / "base" / "splits" / "manifest.json").content_hash == manifest.content_hash

    # Modifying VAULT rows has zero effect on chosen group or removed row IDs (no vault read)
    vault_ids = set(pl.read_parquet(manifest.vault_idx_path)[ROW_ID_COL].to_list())
    df_base = pl.read_parquet(manifest.parquet_path)
    df_mod = df_base.with_columns(
        pl.when(pl.col(ROW_ID_COL).is_in(list(vault_ids)))
        .then(pl.col("x0") * 100.0)
        .otherwise(pl.col("x0"))
        .alias("x0"),
        pl.when(pl.col(ROW_ID_COL).is_in(list(vault_ids)))
        .then(pl.lit("VAULT_ONLY"))
        .otherwise(pl.col("group"))
        .alias("group"),
    )
    mod_pq = tmp_path / "mod" / "mod.parquet"
    mod_pq.parent.mkdir(parents=True, exist_ok=True)
    df_mod.write_parquet(mod_pq)
    manifest2 = create_four_way_split(mod_pq, settings, tmp_path / "mod" / "splits", seed=42)
    r3 = inject_subgroup_underrepresented(
        manifest2, settings, severity=0.75, seed=15, out_dir=tmp_path / "u3"
    )
    assert r1.ground_truth.details == r3.ground_truth.details
    assert VaultAccess().audit_log == []


def test_noisy_labels_asymmetric_train_only_class_pair_and_vault_independent(
    tmp_path: Path,
) -> None:
    manifest, settings = _make_split_dataset(tmp_path / "base", n_rows=500)

    r1 = inject_noisy_labels(
        manifest,
        settings,
        severity=0.25,
        seed=21,
        out_dir=tmp_path / "a1",
        mode="noisy_labels_asymmetric",
    )
    r2 = inject_noisy_labels_asymmetric(
        manifest, settings, severity=0.25, seed=21, out_dir=tmp_path / "a2"
    )
    assert r1.ground_truth.failure_type == FailureType.NOISY_LABELS
    assert r1.ground_truth.affected_splits == [SplitName.TRAIN]
    assert r1.ground_truth.details == r2.ground_truth.details
    assert r1.ground_truth.details["mode"] == "noisy_labels_asymmetric"
    assert r1.ground_truth.details["p"] == 0.25
    src_cls, tgt_cls = r1.ground_truth.details["class_pair"]
    assert src_cls != tgt_cls
    assert set(r1.split_parquet_overrides.keys()) == {SplitName.TRAIN}

    orig_train = load_split_lazy(manifest, SplitName.TRAIN).sort(ROW_ID_COL).collect()
    corr_train = pl.read_parquet(r1.split_parquet_overrides[SplitName.TRAIN]).sort(ROW_ID_COL)
    changed_mask = orig_train["target"] != corr_train["target"]
    changed_ids = corr_train.filter(changed_mask)[ROW_ID_COL].to_list()
    assert changed_ids == sorted(r1.ground_truth.details["affected_row_ids"])
    assert orig_train.filter(changed_mask)["target"].unique().to_list() == [src_cls]
    assert corr_train.filter(changed_mask)["target"].unique().to_list() == [tgt_cls]

    # Manifest content hash remains intact
    assert (
        load_split_manifest(tmp_path / "base" / "splits" / "manifest.json").content_hash
        == manifest.content_hash
    )

    # VAULT independence: perturbing VAULT rows changes nothing in class_pair or affected_row_ids
    vault_ids = set(pl.read_parquet(manifest.vault_idx_path)[ROW_ID_COL].to_list())
    df_base = pl.read_parquet(manifest.parquet_path)
    df_mod = df_base.with_columns(
        pl.when(pl.col(ROW_ID_COL).is_in(list(vault_ids)))
        .then(pl.col("x0") * 50.0)
        .otherwise(pl.col("x0"))
        .alias("x0")
    )
    mod_pq = tmp_path / "mod" / "mod.parquet"
    mod_pq.parent.mkdir(parents=True, exist_ok=True)
    df_mod.write_parquet(mod_pq)
    manifest2 = create_four_way_split(mod_pq, settings, tmp_path / "mod" / "splits", seed=42)
    r3 = inject_noisy_labels_asymmetric(
        manifest2, settings, severity=0.25, seed=21, out_dir=tmp_path / "a3"
    )
    assert r1.ground_truth.details == r3.ground_truth.details
    assert VaultAccess().audit_log == []


def test_data_shift_tilt_determinism_labels_intact_overlap_and_vault_independent(
    tmp_path: Path,
) -> None:
    manifest, settings = _make_split_dataset(tmp_path / "base", n_rows=600)

    r1 = inject_data_shift(
        manifest,
        settings,
        severity=0.50,
        seed=31,
        out_dir=tmp_path / "t1",
        scenario_id="tilt_a",
        mode="data_shift_tilt",
    )
    r2 = inject_data_shift_tilt(
        manifest,
        settings,
        severity=0.50,
        seed=31,
        out_dir=tmp_path / "t2",
        scenario_id="tilt_b",
    )
    assert r1.ground_truth.failure_type == FailureType.DATA_SHIFT
    assert r1.ground_truth.details == r2.ground_truth.details
    assert r1.ground_truth.details["mode"] == "data_shift_tilt"
    assert r1.ground_truth.details["labels_modified"] is False
    assert r1.ground_truth.details["seed"] == 31
    assert isinstance(r1.ground_truth.details["beta"], float)
    assert r1.ground_truth.details["feature"] in {"x0", "x1"}
    assert SplitName.TRAIN not in r1.split_parquet_overrides
    assert set(r1.split_parquet_overrides.keys()) == {
        SplitName.VALIDATION,
        SplitName.VAULT,
        SplitName.TEST,
    }

    # Labels & kept feature values remain exact subset (overlap preserved, no extrapolation)
    for split_name in (SplitName.VALIDATION, SplitName.TEST):
        orig = load_split_lazy(manifest, split_name).sort(ROW_ID_COL).collect()
        tilted = pl.read_parquet(r1.split_parquet_overrides[split_name]).sort(ROW_ID_COL)
        assert 1 <= tilted.height < orig.height
        kept_ids = set(tilted[ROW_ID_COL].to_list())
        assert kept_ids.issubset(set(orig[ROW_ID_COL].to_list()))
        expected = orig.filter(pl.col(ROW_ID_COL).is_in(list(kept_ids))).sort(ROW_ID_COL)
        assert tilted["target"].to_list() == expected["target"].to_list()
        assert np.allclose(tilted["x0"].to_numpy(), expected["x0"].to_numpy())
        assert np.allclose(tilted["x1"].to_numpy(), expected["x1"].to_numpy())

    # Manifest content hash remains intact and TRAIN untouched
    assert (
        load_split_manifest(tmp_path / "base" / "splits" / "manifest.json").content_hash
        == manifest.content_hash
    )
    assert load_split_lazy(manifest, SplitName.TRAIN).collect().height == manifest.row_counts["train"]

    # Vault independence: extreme modification of VAULT rows never alters tilt_spec (feature/beta) or VAL kept rows
    vault_ids = set(pl.read_parquet(manifest.vault_idx_path)[ROW_ID_COL].to_list())
    df_base = pl.read_parquet(manifest.parquet_path)
    df_mod = df_base.with_columns(
        pl.when(pl.col(ROW_ID_COL).is_in(list(vault_ids)))
        .then(pl.col("x0") * 100.0 + 50.0)
        .otherwise(pl.col("x0"))
        .alias("x0"),
        pl.when(pl.col(ROW_ID_COL).is_in(list(vault_ids)))
        .then(pl.col("x1") * -80.0)
        .otherwise(pl.col("x1"))
        .alias("x1"),
    )
    mod_pq = tmp_path / "mod" / "mod.parquet"
    mod_pq.parent.mkdir(parents=True, exist_ok=True)
    df_mod.write_parquet(mod_pq)
    manifest2 = create_four_way_split(mod_pq, settings, tmp_path / "mod" / "splits", seed=42)
    r3 = inject_data_shift_tilt(
        manifest2,
        settings,
        severity=0.50,
        seed=31,
        out_dir=tmp_path / "t3",
        scenario_id="tilt_c",
    )
    assert r1.ground_truth.details["tilt_spec"] == r3.ground_truth.details["tilt_spec"]
    val_1 = pl.read_parquet(r1.split_parquet_overrides[SplitName.VALIDATION])[ROW_ID_COL].to_list()
    val_3 = pl.read_parquet(r3.split_parquet_overrides[SplitName.VALIDATION])[ROW_ID_COL].to_list()
    assert val_1 == val_3
