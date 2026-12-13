"""Tests for Group E-b cached outcome grid builder and offline evaluation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from modelmedic.chooser import (
    STOP_ACTION_ID,
    build_outcome_grid,
    evaluate_offline,
    load_chooser_training_table,
)
from modelmedic.chooser.baselines import RandomBaseline
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.models import Base
from modelmedic.db.repository import Repository


def _test_settings(root: Path) -> AppSettings:
    return AppSettings(
        data_dir=root / "data",
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(root / 'mlruns').as_posix()}",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
        chooser_grid_size="small",
        chooser_grid_rows=200,
        chooser_max_attempts=3,
        verifier_bootstrap_resamples=20,
        detector_min_group_size=10,
        detector_subgroup_bootstrap_resamples=50,
        detector_subgroup_max_resamples=200,
        detector_noise_k_folds=2,
        detector_shap_max_rows=50,
        detector_perm_max_rows=50,
        detector_perm_repeats=2,
    )


@pytest.fixture(scope="module")
def small_grid_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[pl.DataFrame, Path, Path, Path]:
    root = tmp_path_factory.mktemp("chooser_small_grid")
    grid_path = root / "data" / "grid_small.parquet"
    work_dir = root / "work"
    df = build_outcome_grid(
        out_parquet_path=grid_path,
        work_dir=work_dir,
        app_settings=_test_settings(root),
        grid_size="small",
        seed=42,
        verbose=False,
    )
    return df, grid_path, work_dir, root


@pytest.mark.slow
def test_tiny_grid_build_replay_evaluate_and_db_persist(
    small_grid_bundle: tuple[pl.DataFrame, Path, Path, Path], tmp_path: Path
) -> None:
    df, grid_path, _, bundle_root = small_grid_bundle
    settings = _test_settings(bundle_root)
    assert grid_path.exists()
    assert df.height > 10
    assert {"clean", "subgroup_underrepresented", "noisy_labels_uniform", "data_shift_tilt"} <= set(
        df["failure_mode"].to_list()
    )
    assert "vault_accepted" in df.columns
    assert "vault_gain" in df.columns
    assert "reward_half_b" in df.columns
    assert "materialized" in df.columns

    # Clean scenarios must have materialized == False and STOP row present
    clean_rows = df.filter(pl.col("failure_mode") == "clean")
    assert all(not m for m in clean_rows["materialized"].to_list())
    assert STOP_ACTION_ID in clean_rows["action_id"].to_list()

    # Vault-column guard: training table loader must drop every vault_* column
    train_tbl = load_chooser_training_table(grid_path)
    assert not any(c.startswith("vault_") for c in train_tbl.columns)

    # DB persistence check via SQLite
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        repo = Repository(session)
        res = evaluate_offline(
            df,
            split_mode="random",
            app_settings=settings,
            seed=42,
            weights_dir=tmp_path / "weights",
            out_csv_path=tmp_path / "eval_random.csv",
            repo=repo,
            extra_arms={"custom_slot": lambda: RandomBaseline(seed=99)},
        )
        session.commit()
        versions = repo.list_chooser_versions()
        assert {v.algorithm for v in versions} == {"linucb", "thompson_sampling"}

    assert Path(res["csv_path"]).exists()
    assert Path(res["family_csv_path"]).exists()
    assert res["by_failure_family"]
    assert res["family_power_stats"]
    first_row = res["summary"][0]
    assert "mean_raw_gain" in first_row
    assert "diff_vs_best_single" in first_row
    assert "raw_diff_vs_playbook" in first_row
    arms = {row["arm"] for row in res["summary"]}
    expected_arms = {
        "linucb",
        "thompson_sampling",
        "context_free_bandit",
        "supervised_ref",
        "random",
        "try_everything",
        "fixed_playbook",
        "best_single_action",
        "oracle",
        "custom_slot",
    }
    assert expected_arms <= arms

    # Also verify LODO and LOFO split modes run cleanly on the small grid
    res_lodo = evaluate_offline(
        df,
        split_mode="leave_one_dataset_out",
        app_settings=settings,
        seed=42,
        weights_dir=tmp_path / "weights",
        out_csv_path=tmp_path / "eval_lodo.csv",
    )
    res_lofo = evaluate_offline(
        df,
        split_mode="leave_one_family_out",
        app_settings=settings,
        seed=42,
        weights_dir=tmp_path / "weights",
        out_csv_path=tmp_path / "eval_lofo.csv",
    )
    assert res_lodo["summary"] and res_lofo["summary"]

    # Determinism by seed (same arm set)
    res_base = evaluate_offline(
        df,
        split_mode="random",
        app_settings=settings,
        seed=42,
        weights_dir=tmp_path / "weights_b",
        out_csv_path=tmp_path / "eval_random_b.csv",
    )
    res_repeat = evaluate_offline(
        df,
        split_mode="random",
        app_settings=settings,
        seed=42,
        weights_dir=tmp_path / "weights2",
        out_csv_path=tmp_path / "eval_random_2.csv",
    )
    assert res_base["summary"] == res_repeat["summary"]


@pytest.mark.slow
def test_grid_resume_after_interruption_gives_identical_table(
    small_grid_bundle: tuple[pl.DataFrame, Path, Path, Path],
    tmp_path: Path,
) -> None:
    full_df, _, work_dir, bundle_root = small_grid_bundle
    settings = _test_settings(bundle_root)
    resume_grid = tmp_path / "grid_resume.parquet"
    resume_work = tmp_path / "work"
    shutil.copytree(work_dir, resume_work, dirs_exist_ok=True)

    # Simulate interruption: drop last 2 rows and resume from partial Parquet + JSONL
    partial_df = full_df.head(max(1, full_df.height - 2))
    partial_df.write_parquet(resume_grid)
    journal_path = resume_grid.with_suffix(".jsonl")
    journal_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in partial_df.to_dicts()) + "\n",
        encoding="utf-8",
    )

    resumed_df = build_outcome_grid(
        out_parquet_path=resume_grid,
        work_dir=resume_work,
        app_settings=settings,
        grid_size="small",
        seed=42,
        verbose=False,
    )
    assert resumed_df.shape == full_df.shape
    a_rows = resumed_df.sort(["scenario_id", "action_id"]).to_dicts()
    b_rows = full_df.sort(["scenario_id", "action_id"]).to_dicts()
    ignore_cols = {"time_cost_sec", "reward_half_b"}
    for idx, (ra, rb) in enumerate(zip(a_rows, b_rows, strict=True)):
        for k in ra:
            if k in ignore_cols:
                continue
            assert ra[k] == rb[k], f"Mismatch at row {idx} col '{k}': {ra[k]!r} != {rb[k]!r}"
    assert resumed_df.sort(["scenario_id", "action_id"])["reward_half_b"].to_list() == pytest.approx(
        full_df.sort(["scenario_id", "action_id"])["reward_half_b"].to_list(), abs=0.02
    )


def test_vault_column_guard_in_offline_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if chooser training/replay ever receives any `vault_*` column."""
    import modelmedic.chooser.offline_eval as oe

    rows = [
        {
            "schema_version": "1.0",
            "scenario_id": f"sc_{i}",
            "dataset_name": "d1" if i < 4 else "d2",
            "model_family": "logreg",
            "adapter_level": "refittable",
            "failure_mode": "noisy_labels_uniform",
            "severity": 0.25,
            "seed": 42,
            "materialized": True,
            "materialized_drop_half_a": 0.1,
            "action_id": aid,
            "repair_name": "downweight_noise" if aid != STOP_ACTION_ID else STOP_ACTION_ID,
            "is_stop": aid == STOP_ACTION_ID,
            "required_level": "refittable",
            "action_targets_json": '["noisy_labels"]',
            "status": "ok",
            "time_cost_sec": 0.5,
            "val_base_acc": 0.7,
            "half_a_base_acc": 0.7,
            "half_b_base_acc": 0.7,
            "val_full_target_gain": 0.05,
            "val_full_overall_gain": 0.05,
            "val_full_worst_other_drop": 0.0,
            "val_half_a_target_gain": 0.05,
            "val_half_a_overall_gain": 0.05,
            "val_half_a_worst_other_drop": 0.0,
            "val_half_b_target_gain": 0.05,
            "val_half_b_overall_gain": 0.05,
            "val_half_b_worst_other_drop": 0.0,
            "val_half_b_harm_elsewhere": 0.0,
            "reward_half_b": 0.05 if aid != STOP_ACTION_ID else 0.0,
            "vault_accepted": aid != STOP_ACTION_ID,
            "vault_gain": 0.04 if aid != STOP_ACTION_ID else 0.0,
            "vault_harm": 0.0,
            "context_vector_json": json.dumps([1.0, 0.0, 1.0, 0.0]),
            "primary_failure_type": "noisy_labels",
            "diagnosis_severity": 0.25,
            "findings_json": "[]",
        }
        for i in range(6)
        for aid in ("downweight_noise@0.2", STOP_ACTION_ID)
    ]
    raw_df = pl.DataFrame(rows)
    orig_replay = oe._replay_train_bandit

    def guarded_replay(chooser, train_ids, train_groups, *, seed: int) -> None:  # type: ignore[no-untyped-def]
        for sc_rows in train_groups.values():
            for r in sc_rows:
                assert not any(k.startswith("vault_") for k in r), (
                    "vault_* column leaked into chooser training/replay!"
                )
        orig_replay(chooser, train_ids, train_groups, seed=seed)

    monkeypatch.setattr(oe, "_replay_train_bandit", guarded_replay)
    out = evaluate_offline(
        raw_df,
        split_mode="random",
        app_settings=_test_settings(tmp_path),
        weights_dir=tmp_path / "w",
        out_csv_path=tmp_path / "out.csv",
    )
    assert out["summary"]


def test_fast_grid_build_resume_eval_and_db_persist(tmp_path: Path) -> None:
    """Fast smoke test exercising grid build, resume, vault-column guard, offline eval, and DB persistence."""
    from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry

    fast_reg = RepairRegistry()
    for rname in ("group_balance", "downweight_noise", "threshold_postprocess"):
        fast_reg.register(DEFAULT_REGISTRY.get(rname))

    settings = _test_settings(tmp_path)
    grid_path = tmp_path / "data" / "grid_fast.parquet"
    work_dir = tmp_path / "work"
    df = build_outcome_grid(
        out_parquet_path=grid_path,
        work_dir=work_dir,
        app_settings=settings,
        grid_size="small",
        scenario_slice=(0, 2),
        registry=fast_reg,
        seed=42,
        verbose=False,
    )
    assert grid_path.exists()
    assert df.height > 2
    assert {"clean", "subgroup_underrepresented"} <= set(
        df["failure_mode"].to_list()
    )
    train_tbl = load_chooser_training_table(grid_path)
    assert not any(c.startswith("vault_") for c in train_tbl.columns)

    # Resume smoke check
    partial_df = df.head(max(1, df.height - 1))
    resume_grid = tmp_path / "data" / "grid_resume_fast.parquet"
    partial_df.write_parquet(resume_grid)
    resume_grid.with_suffix(".jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in partial_df.to_dicts()) + "\n",
        encoding="utf-8",
    )
    resumed_df = build_outcome_grid(
        out_parquet_path=resume_grid,
        work_dir=work_dir,
        app_settings=settings,
        grid_size="small",
        scenario_slice=(0, 2),
        registry=fast_reg,
        seed=42,
        verbose=False,
    )
    assert resumed_df.shape == df.shape

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        repo = Repository(session)
        res = evaluate_offline(
            df,
            split_mode="random",
            app_settings=settings,
            seed=42,
            weights_dir=tmp_path / "weights",
            out_csv_path=tmp_path / "eval_random.csv",
            repo=repo,
        )
        session.commit()
        assert res["summary"]
        assert {v.algorithm for v in repo.list_chooser_versions()} == {"linucb", "thompson_sampling"}


@pytest.mark.slow
def test_medium_grid_and_offline_evaluation_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    settings = AppSettings(
        data_dir=data_dir,
        memory_limit_mb=512,
        mlflow_uri=f"file:///{(tmp_path / 'mlruns').as_posix()}",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
        chooser_grid_size="medium",
        chooser_grid_rows=20_000,
        chooser_max_attempts=3,
    )
    grid_path = data_dir / "chooser_grid_medium.parquet"
    work_dir = tmp_path / ".grid_work_medium"
    df = build_outcome_grid(
        out_parquet_path=grid_path,
        work_dir=work_dir,
        app_settings=settings,
        grid_size="medium",
        seed=42,
        verbose=True,
    )
    assert df.height > 100
    for mode in ("random", "leave_one_dataset_out", "leave_one_family_out"):
        res = evaluate_offline(
            df,
            split_mode=mode,  # type: ignore[arg-type]
            app_settings=settings,
            weights_dir=tmp_path / "weights",
            out_csv_path=tmp_path / f"chooser_eval_{mode}.csv",
            seed=42,
        )
        assert Path(res["csv_path"]).exists()
