"""Fast unit tests for scripts/verify_shift_reproducibility.py comparison logic."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import polars as pl


def _load_module() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "verify_shift_reproducibility.py"
    spec = importlib.util.spec_from_file_location("verify_shift_reproducibility", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_select_compare_and_summarize_synthetic_rows() -> None:
    mod = _load_module()
    df = pl.DataFrame(
        [
            {
                "scenario_id": "shift__a__tilt",
                "policy": "fixed_playbook",
                "failure_family": "shift",
                "failure_mode": "data_shift_tilt",
                "model_family": "lightgbm",
                "dataset_name": "synth_credit_tabular",
                "severity": 0.55,
                "seed": 100,
                "final_status": "NO_SAFE_REPAIR_ORIGINAL_KEPT",
                "accepted": False,
                "verifier_gain": -0.01,
                "time_sec": 3.0,
            },
            {
                "scenario_id": "shift__b__mean_scale",
                "policy": "fixed_playbook",
                "failure_family": "shift",
                "failure_mode": "data_shift_mean_scale",
                "model_family": "logreg",
                "dataset_name": "synth_credit_tabular",
                "severity": 0.5,
                "seed": 101,
                "final_status": "ACCEPTED_AWAITING_APPROVAL",
                "accepted": True,
                "verifier_gain": 0.08,
                "time_sec": 2.0,
            },
            {
                "scenario_id": "noise__c__uniform",
                "policy": "fixed_playbook",
                "failure_family": "noise",
                "failure_mode": "noisy_labels_uniform",
                "model_family": "logreg",
                "dataset_name": "synth_credit_tabular",
                "severity": 0.3,
                "seed": 102,
                "final_status": "NO_SAFE_REPAIR_ORIGINAL_KEPT",
                "accepted": False,
                "verifier_gain": 0.0,
                "time_sec": 1.5,
            },
            {
                "scenario_id": "shift__a__tilt",
                "policy": "random",
                "failure_family": "shift",
                "failure_mode": "data_shift_tilt",
                "model_family": "lightgbm",
                "dataset_name": "synth_credit_tabular",
                "severity": 0.55,
                "seed": 100,
                "final_status": "NO_SAFE_REPAIR_ORIGINAL_KEPT",
                "accepted": False,
                "verifier_gain": 0.0,
                "time_sec": 1.0,
            },
        ]
    )

    selected = mod.select_scenarios(df, mean_scale_controls=1, non_shift_controls=1)
    assert [r["scenario_id"] for r in selected] == [
        "shift__a__tilt",
        "shift__b__mean_scale",
        "noise__c__uniform",
    ]
    assert len(mod.select_scenarios(df, limit=2)) == 2

    c_match = mod.compare_result_row(
        selected[1],
        {
            "final_status": "ACCEPTED_AWAITING_APPROVAL",
            "accepted": True,
            "verifier_gain": 0.08,
            "ci_lower": 0.02,
            "ci_upper": 0.14,
            "time_sec": 2.1,
        },
    )
    c_diff = mod.compare_result_row(
        selected[0],
        {
            "final_status": "ACCEPTED_AWAITING_APPROVAL",
            "accepted": True,
            "verifier_gain": 0.04,
            "ci_lower": 0.01,
            "ci_upper": 0.07,
            "time_sec": 3.2,
        },
    )
    assert c_match["exact_match"] is True
    assert c_diff["exact_match"] is False
    assert c_diff["status_match"] is False
    assert c_diff["accepted_match"] is False
    assert c_diff["gain_diff"] == 0.05

    summary = mod.summarize_comparisons([c_match, c_diff])
    assert summary == {
        "total": 2,
        "exact_matches": 1,
        "status_changed": 1,
        "accepted_changed": 1,
        "max_abs_gain_diff": 0.05,
    }
