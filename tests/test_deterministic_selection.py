"""Unit tests for deterministic candidate selection (D-M3-05)."""

from __future__ import annotations

from modelmedic.chooser import ActionSpec, compute_reward, select_best_candidate
from modelmedic.types import (
    ConfidenceInterval,
    FailureType,
    Finding,
    RepairResult,
    RepairStatus,
)


def _make_finding() -> Finding:
    return Finding(
        failure_type=FailureType.DATA_SHIFT,
        affected_group=None,
        affected_columns=["x0"],
        evidence_numbers={"psi": 0.3},
        severity=0.45,
        sample_size=200,
        confidence_interval=ConfidenceInterval(lower=0.1, upper=0.4, level=0.95),
    )


def _make_repair(action_id: str, overall_delta: float, time_cost_sec: float) -> tuple[ActionSpec, RepairResult]:
    spec = ActionSpec(
        action_id=action_id,
        repair_name=action_id,
        targets=(FailureType.DATA_SHIFT,),
        requires_refittable=False,
        parameters={},
    )
    res = RepairResult(
        repair_name=action_id,
        status=RepairStatus.OK,
        time_cost_sec=time_cost_sec,
        overall_val_metrics={"delta_accuracy": overall_delta},
        target_val_metrics={"delta_accuracy": overall_delta},
        per_group_val_metrics={},
        reason="",
    )
    return spec, res


def test_select_best_candidate_ignores_time_cost_sec_near_tie() -> None:
    finding = _make_finding()
    # Two candidates 0.001 apart on validation quality (like s2448)
    for t_fast, t_slow in ((0.01, 20.0), (20.0, 0.01), (5.0, 5.0)):
        spec_a, res_a = _make_repair("importance_reweight@clip20", 0.0050, t_fast)
        spec_b, res_b = _make_repair("threshold_postprocess", 0.0040, t_slow)
        rew_a = compute_reward(action=spec_a, repair_result=res_a, finding=finding)
        rew_b = compute_reward(action=spec_b, repair_result=res_b, finding=finding)
        winner, _, _ = select_best_candidate(
            [(spec_b, res_b, rew_b), (spec_a, res_a, rew_a)],
            findings=[finding],
        )
        assert winner.action_id == "importance_reweight@clip20"

    # Verify compute_reward itself still includes runtime cost for chooser updates
    spec_f, res_f = _make_repair("fast_action", 0.05, 0.1)
    spec_s, res_s = _make_repair("slow_action", 0.05, 30.0)
    assert compute_reward(action=spec_f, repair_result=res_f, finding=finding) > compute_reward(
        action=spec_s, repair_result=res_s, finding=finding
    )


def test_select_best_candidate_tie_breaks_by_action_id() -> None:
    finding = _make_finding()
    spec_z, res_z = _make_repair("z_repair", 0.02, 0.1)
    spec_a, res_a = _make_repair("a_repair", 0.02, 10.0)

    w1, _, _ = select_best_candidate([(spec_z, res_z, 0.02), (spec_a, res_a, 0.001)], findings=[finding])
    w2, _, _ = select_best_candidate([(spec_a, res_a, 0.001), (spec_z, res_z, 0.02)], findings=[finding])
    assert w1.action_id == "a_repair"
    assert w2.action_id == "a_repair"
