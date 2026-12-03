"""Tests for Milestone 2 Group A shared contract types and prefixed settings."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from modelmedic.data.settings_loader import load_app_settings
from modelmedic.types import (
    AdapterLevel,
    ChooserContext,
    ChooserDecision,
    ConfidenceInterval,
    Diagnosis,
    FailureType,
    Finding,
    RepairAction,
    RepairResult,
    RepairStatus,
    VerificationResult,
)


def test_finding_and_diagnosis_validation() -> None:
    ci = ConfidenceInterval(lower=0.05, upper=0.20, level=0.95)
    f_high = Finding(
        failure_type=FailureType.SUBGROUP_DROP,
        affected_group="group=B",
        affected_columns=["group"],
        evidence_numbers={"gap": 0.12, "group_acc": 0.71, "overall_acc": 0.83},
        severity=0.8,
        sample_size=120,
        confidence_interval=ci,
    )
    f_low = Finding(
        failure_type=FailureType.DATA_SHIFT,
        affected_columns=["x0"],
        evidence_numbers={"psi": 0.25},
        severity=0.3,
        sample_size=200,
        confidence_interval=ConfidenceInterval(lower=0.1, upper=0.4),
    )
    diag = Diagnosis(
        findings=[f_high, f_low],
        feature_importance={"x0": 0.6},
        per_group_metrics={"group=B": {"accuracy": 0.71}},
    )
    assert len(diag.findings) == 2

    # Bad CI bounds rejected
    with pytest.raises(ValidationError):
        ConfidenceInterval(lower=0.5, upper=0.1)

    # Empty evidence_numbers rejected
    with pytest.raises(ValidationError):
        Finding(
            failure_type=FailureType.NOISY_LABELS,
            evidence_numbers={},
            severity=0.5,
            sample_size=50,
            confidence_interval=ci,
        )

    # Unranked findings rejected
    with pytest.raises(ValidationError, match="ranked"):
        Diagnosis(findings=[f_low, f_high])


def test_repair_verifier_and_chooser_contracts() -> None:
    action = RepairAction(
        repair_name="subgroup_reweight",
        parameters={"multiplier": 2.0},
        target_failure=FailureType.SUBGROUP_DROP,
        required_model_level=AdapterLevel.REFITTABLE,
    )
    res = RepairResult(
        repair_name=action.repair_name,
        target_val_metrics={"group_acc": 0.82},
        overall_val_metrics={"accuracy": 0.84},
        time_cost_sec=1.2,
        what_changed="Reweighted group=B by 2.0x",
        parameters=action.parameters,
        status=RepairStatus.OK,
    )
    assert res.status == RepairStatus.OK

    # Failed/skipped without reason rejected
    with pytest.raises(ValidationError, match="reason"):
        RepairResult(
            repair_name="x",
            time_cost_sec=0.1,
            status=RepairStatus.FAILED,
            reason="",
        )

    ver = VerificationResult(
        accepted=True,
        reason="Targeted gain exceeds margin with no harm elsewhere.",
        targeted_gain=0.11,
        harm_elsewhere=0.0,
        confidence_interval=ConfidenceInterval(lower=0.04, upper=0.18),
        run_id="run_42",
        thresholds_used={"min_gain_margin": 0.01, "max_harm_tolerance": 0.02},
    )
    assert ver.accepted is True

    ctx = ChooserContext(
        failure_type=FailureType.SUBGROUP_DROP,
        severity=0.6,
        affected_group_size=100,
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        log_rows=3.0,
        n_features=10,
        class_imbalance=0.3,
        time_used_sec=2.5,
        tried_repairs=[],
        feature_vector=[1.0, 0.0, 0.0, 0.6],
    )
    dec = ChooserDecision(
        selected_repair="subgroup_reweight",
        expected_reward=0.09,
        arm_scores={"subgroup_reweight": 0.09},
        masked_repairs=["threshold_tune"],
        used_cold_start=True,
    )
    assert ctx.n_features == 10 and dec.selected_repair == "subgroup_reweight"


def test_m2_contracts_never_expose_vault_fields_and_settings_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for cls in (
        Finding,
        Diagnosis,
        RepairAction,
        RepairResult,
        VerificationResult,
        ChooserContext,
        ChooserDecision,
    ):
        fields = set(cls.model_fields.keys())
        assert not any("vault_idx" in f or "vault_rows" in f for f in fields)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "MEMORY_LIMIT_MB=1024",
                f"DATA_DIR={tmp_path / 'data'}",
                "MLFLOW_URI=./mlruns",
                "DB_URL=sqlite:///./test.db",
                "DETECTOR_MIN_GROUP_SIZE=25",
                "VERIFIER_MAX_HARM_TOLERANCE=0.02",
                "STOP_PATIENCE=3",
            ]
        ),
        encoding="utf-8",
    )
    for k in ("MEMORY_LIMIT_MB", "DATA_DIR", "MLFLOW_URI", "DB_URL"):
        monkeypatch.delenv(k, raising=False)
    s = load_app_settings(env_file=env_file)
    assert s.detector_min_group_size == 25
    assert s.verifier_max_harm_tolerance == 0.02
    assert s.stop_patience == 3
