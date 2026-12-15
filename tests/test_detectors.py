"""Tests for Group B5 detector scoring harness (`src/modelmedic/detectors/scoring.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from modelmedic.data.splits import VaultAccess
from modelmedic.detectors.scoring import (
    DetectorScenario,
    build_detector_scenario_grid,
    format_detector_score_summary,
    score_detectors,
    summarize_detector_scores,
)


def test_score_detectors_fast_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data_fast"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    csv_out = data_dir / "detector_scores_fast.csv"
    scenarios = [
        DetectorScenario(
            scenario_id=f"fast_{ft}",
            dataset_name="synth_binary",
            failure_type=ft,
            severity=0.0 if ft == "clean" else 0.40,
            model_family="logreg",
            seed=77,
        )
        for ft in ("subgroup_drop", "noisy_labels", "data_shift", "clean")
    ]
    df = score_detectors(scenarios, work_dir=tmp_path / "work_fast", output_csv_path=csv_out, time_budget_sec=60.0)
    assert len(df) == 4
    assert not df["vault_touched"].any()
    summary = summarize_detector_scores(df, budget_exhausted=False, elapsed_total_sec=1.0)
    assert "subgroup" in summary.clean_false_positives
    assert format_detector_score_summary(summary)


@pytest.mark.slow
def test_score_detectors_small_grid_budget_vault_safe_and_clean_fp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    csv_out = data_dir / "detector_scores.csv"

    scenarios = build_detector_scenario_grid(full_grid=False)
    df = score_detectors(
        scenarios,
        work_dir=tmp_path / "work",
        output_csv_path=csv_out,
        time_budget_sec=600.0,
    )

    assert csv_out.exists()
    assert len(df) == len(scenarios)
    assert not df.attrs["summary"]["budget_exhausted"]

    expected_cols = {
        "scenario_id",
        "dataset",
        "failure_type",
        "severity",
        "model_family",
        "seed",
        "subgroup_fired",
        "noise_fired",
        "shift_fired",
        "subgroup_time_sec",
        "noise_time_sec",
        "shift_time_sec",
        "total_time_sec",
        "subgroup_localized",
        "realized_subgroup_gap",
        "realized_group_val_size",
        "realized_gap_bucket",
        "noise_rate_est",
        "noise_rate_abs_error",
        "noise_top_k_precision",
        "noise_suspect_top_group",
        "noise_suspect_concentration",
        "noise_suspect_chance_share",
        "noise_suspect_p_value",
        "shift_feature_precision",
        "shift_feature_recall",
        "shift_domain_auc",
        "vault_touched",
    }
    assert expected_cols.issubset(set(df.columns))
    assert not df["vault_touched"].any()

    # Audit log may contain only injector `scenario_build:` entries, never detector reads
    ledger = VaultAccess(ledger_path=data_dir / "vault_ledger.db")
    non_build_entries = [e for e in ledger.audit_log if not e.run_id.startswith("scenario_build:")]
    assert non_build_entries == []

    summary = summarize_detector_scores(
        df,
        budget_exhausted=df.attrs["summary"]["budget_exhausted"],
        elapsed_total_sec=df.attrs["summary"]["elapsed_total_sec"],
    )
    print("\n" + format_detector_score_summary(summary))

    # Clean false positives must stay <= 5% per detector on the small grid
    for det_name in ("subgroup", "noise", "shift"):
        assert summary.clean_false_positives[det_name]["rate"] <= 0.05

    # B5b realized-gap, noise-concentration separation, and per-severity noise range flags
    assert summary.subgroup_power_by_realized_gap
    assert int(summary.subgroup_catch_rate_above_threshold["eligible"] or 0) >= 1
    assert "subgroup_drop" in summary.noise_vs_subgroup_concentration
    assert "noisy_labels" in summary.noise_vs_subgroup_concentration
    assert summary.noise_rate_by_severity["0.30"]["outside_valid_range"] is False
    assert summary.noise_rate_by_severity["0.50"]["outside_valid_range"] is True
    assert summary.noise_rate_by_severity["0.70"]["outside_valid_range"] is True

    assert set(df["failure_type"].unique()) == {"subgroup_drop", "noisy_labels", "data_shift", "clean"}
    assert set(df["dataset"].unique()) == {"synth_binary", "synth_multiclass", "sklearn_breast_cancer"}
    assert set(df["model_family"].unique()) == {"logreg", "random_forest", "hist_gbm"}


def test_detector_scoring_full_grid_flag_and_time_budget_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DETECTOR_SCORING_FULL_GRID", "true")
    full_scenarios = build_detector_scenario_grid()
    assert len(full_scenarios) >= 720
    clean_count = sum(1 for sc in full_scenarios if sc.failure_type == "clean")
    assert clean_count >= 150

    monkeypatch.setenv("DETECTOR_SCORING_FULL_GRID", "false")
    small_scenarios = build_detector_scenario_grid()
    assert 60 <= len(small_scenarios) <= 120

    # Immediate budget exhaustion returns empty/partial DataFrame gracefully
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data_b"))
    df_budget = score_detectors(
        small_scenarios,
        work_dir=tmp_path / "work_b",
        output_csv_path=tmp_path / "data_b" / "budget.csv",
        time_budget_sec=0.0,
    )
    assert df_budget.attrs["summary"]["budget_exhausted"] is True
    assert len(df_budget) == 0


def test_score_detectors_tiny_budget_stops_early_and_writes_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiny positive budget exhausts mid-run, stops before all scenarios finish, and writes CSV."""
    data_dir = tmp_path / "data_tiny_budget"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    csv_out = data_dir / "tiny_budget.csv"

    scenarios = [
        DetectorScenario(
            scenario_id=f"budget_{i}_{ft}",
            dataset_name="synth_binary",
            failure_type=ft,
            severity=0.0 if ft == "clean" else 0.40,
            model_family="random_forest",
            seed=50 + i,
        )
        for i, ft in enumerate(
            ("subgroup_drop", "noisy_labels", "data_shift", "clean", "subgroup_drop", "noisy_labels")
        )
    ]

    df = score_detectors(
        scenarios,
        work_dir=tmp_path / "work_tiny_budget",
        output_csv_path=csv_out,
        time_budget_sec=0.2,
    )
    assert csv_out.exists()
    assert df.attrs["summary"]["budget_exhausted"] is True
    assert 1 <= len(df) < len(scenarios)
