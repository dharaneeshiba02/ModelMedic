"""Tests for Milestone 2 Group A shared contract types and prefixed settings."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from modelmedic.data.settings_loader import SettingsError, load_app_settings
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
                "DATABASE_URL=mysql+pymysql://user:pw@localhost:3306/modelmedic_test",
                "DETECTOR_MIN_GROUP_SIZE=25",
                "VERIFIER_MAX_HARM_TOLERANCE=0.02",
                "STOP_PATIENCE=3",
            ]
        ),
        encoding="utf-8",
    )
    for k in ("MEMORY_LIMIT_MB", "DATA_DIR", "MLFLOW_URI", "DB_URL", "DATABASE_URL"):
        monkeypatch.delenv(k, raising=False)
    s = load_app_settings(env_file=env_file)
    assert s.detector_min_group_size == 25
    assert s.verifier_max_harm_tolerance == 0.02
    assert s.stop_patience == 3


def test_m2_contracts_immutability_exclusion_and_aggregates() -> None:
    ci = ConfidenceInterval(lower=0.05, upper=0.20)
    finding = Finding(
        failure_type=FailureType.SUBGROUP_DROP,
        affected_columns=["group"],
        evidence_numbers={"gap": 0.12},
        severity=0.8,
        sample_size=100,
        confidence_interval=ci,
    )
    diag = Diagnosis(findings=[finding])
    ctx = ChooserContext(
        failure_type=FailureType.SUBGROUP_DROP,
        severity=0.8,
        affected_group_size=100,
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        log_rows=3.0,
        n_features=5,
        class_imbalance=0.3,
        time_used_sec=1.0,
        tried_repairs=["r1"],
        feature_vector=[0.1, 0.2],
    )
    dec = ChooserDecision(
        selected_repair="r2",
        expected_reward=0.1,
        masked_repairs=["r1"],
    )
    # 3. Sequence fields on frozen models are immutable tuples
    assert isinstance(finding.affected_columns, tuple)
    assert isinstance(diag.findings, tuple)
    assert isinstance(ctx.tried_repairs, tuple)
    assert isinstance(ctx.feature_vector, tuple)
    assert isinstance(dec.masked_repairs, tuple)

    # 1 & 2. VerificationResult has only aggregate metrics; ChooserContext has no vault/test fields
    ver_fields = set(VerificationResult.model_fields.keys())
    assert not any(
        bad in ver_fields
        for bad in ("vault_row_ids", "vault_predictions", "vault_labels", "vault_idx", "vault_rows")
    )
    bad_ver_payload: dict[str, object] = {
        "accepted": True,
        "reason": "ok",
        "targeted_gain": 0.1,
        "harm_elsewhere": 0.0,
        "confidence_interval": ci,
        "run_id": "run_1",
        "thresholds_used": {"min_gain_margin": 0.01},
        "vault_before": {"preds": [0, 1]},
    }
    with pytest.raises(ValidationError):
        VerificationResult.model_validate(bad_ver_payload)
    ctx_fields = set(ChooserContext.model_fields.keys())
    assert not any("vault" in f or "test" in f for f in ctx_fields)

    # 4. RepairResult excludes candidate_adapter from DB/JSON dumps; failed/skipped valid without candidate
    class _OpaqueAdapter:
        pass

    ok_res = RepairResult(
        repair_name="reweight",
        candidate_adapter=_OpaqueAdapter(),
        time_cost_sec=0.5,
        status=RepairStatus.OK,
    )
    dumped = ok_res.model_dump()
    assert "candidate_adapter" not in dumped
    json_str = ok_res.model_dump_json()
    assert "candidate_adapter" not in json_str

    failed_res = RepairResult(
        repair_name="reweight",
        candidate_adapter=None,
        time_cost_sec=0.1,
        status=RepairStatus.FAILED,
        reason="Insufficient minority samples",
    )
    skipped_res = RepairResult(
        repair_name="reweight",
        time_cost_sec=0.0,
        status=RepairStatus.SKIPPED,
        reason="Black-box adapter cannot refit",
    )
    assert failed_res.candidate_adapter is None and skipped_res.candidate_adapter is None


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        ("VERIFIER_MIN_GAIN_MARGIN", "-0.01"),
        ("VERIFIER_MAX_HARM_TOLERANCE", "1.5"),
        ("VERIFIER_MAX_HARM_TOLERANCE", "-0.1"),
        ("VERIFIER_BOOTSTRAP_RESAMPLES", "5"),
        ("DETECTOR_SUBGROUP_MAX_RESAMPLES", "50"),
        ("DETECTOR_SUBGROUP_MAX_RESAMPLES", "100000"),
        ("STOP_TIME_CAP_SEC", "0"),
    ],
)
def test_settings_rejects_out_of_range_m2_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "MEMORY_LIMIT_MB=1024",
                f"DATA_DIR={tmp_path / 'data'}",
                "MLFLOW_URI=./mlruns",
                "DATABASE_URL=mysql+pymysql://user:pw@localhost:3306/modelmedic_test",
                f"{env_key}={env_val}",
            ]
        ),
        encoding="utf-8",
    )
    for k in ("MEMORY_LIMIT_MB", "DATA_DIR", "MLFLOW_URI", "DB_URL", "DATABASE_URL", env_key):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SettingsError):
        load_app_settings(env_file=env_file)


def test_no_test_file_imports_from_tests_package() -> None:
    """Guard against `from tests.*` / `import tests.*` which breaks plain `pytest` collection."""
    import ast

    tests_dir = Path(__file__).resolve().parent
    offenders: list[str] = []
    for path in sorted(tests_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "tests" or alias.name.startswith("tests."):
                        offenders.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "tests" or mod.startswith("tests."):
                    offenders.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not offenders, "Forbidden `tests.` imports break plain `pytest`: " + "; ".join(offenders)
