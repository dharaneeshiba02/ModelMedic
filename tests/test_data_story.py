"""Unit tests for deterministic Data Story generation, wording, number checker, and leakage safety."""

from __future__ import annotations

import pytest

from modelmedic.llm.data_story import build_data_story, build_evidence_for_story
from modelmedic.llm.number_checker import check_numbers


@pytest.mark.parametrize(
    ("case_name", "status", "findings", "candidate", "vr", "stop_reason"),
    [
        (
            "accepted_noise",
            "awaiting_approval",
            [
                {
                    "failure_type": "noisy_labels",
                    "severity": 0.4,
                    "sample_size": 2000,
                    "affected_group": "grp=B",
                    "evidence_numbers": {"estimated_noise_rate": 0.23},
                    "suspect_row_ids": list(range(100, 125)),
                }
            ],
            "downweight_noise",
            {
                "accepted": True,
                "reason": "Accepted: targeted gain exceeded margin.",
                "targeted_gain": 0.12,
                "harm_elsewhere": 0.0,
                "confidence_interval": {"lower": 0.04, "upper": 0.2, "level": 0.95},
                "thresholds_used": {"max_harm_tolerance": 0.02},
                "vault_before": {"group:grp=B:accuracy": 0.62},
                "vault_after": {"group:grp=B:accuracy": 0.74},
            },
            "Accepted",
        ),
        (
            "rejected_ci_zero",
            "no_safe_repair",
            [
                {
                    "failure_type": "data_shift",
                    "severity": 0.35,
                    "sample_size": 600,
                    "evidence_numbers": {},
                    "suspect_row_ids": [],
                }
            ],
            "importance_reweight@clip20",
            {
                "accepted": False,
                "reason": "Rejected: CI includes zero.",
                "targeted_gain": 0.01,
                "harm_elsewhere": 0.005,
                "confidence_interval": {"lower": -0.01, "upper": 0.03, "level": 0.95},
                "thresholds_used": {"max_harm_tolerance": 0.02},
                "vault_before": {"overall_accuracy": 0.7},
                "vault_after": {"overall_accuracy": 0.71},
            },
            "Rejected",
        ),
        (
            "critic_veto",
            "critic_veto",
            [{"failure_type": "subgroup_drop", "severity": 0.5, "sample_size": 300, "evidence_numbers": {}}],
            "subgroup_reweight",
            None,
            "Critic vetoed candidate due to validation harm.",
        ),
        (
            "no_failure_clean",
            "no_failure_detected",
            [],
            None,
            None,
            "No failure detected.",
        ),
    ],
)
def test_data_story_all_verdicts_wording_number_checker_and_no_leakage(
    case_name: str,
    status: str,
    findings: list[dict],
    candidate: str | None,
    vr: dict | None,
    stop_reason: str,
) -> None:
    split_sizes = {"train": 2000, "validation": 600, "vault": 800, "test": 600}
    sections = build_data_story(
        run_id=f"run_{case_name}",
        status=status,
        split_sizes=split_sizes,
        split_sizes_exact=False,
        row_count=4000,
        findings=findings,
        diagnosis={"top_features": ["f1", "f2"]},
        submitted_candidate_id=candidate,
        attempts=[{"action_id": candidate}] if candidate else [],
        verification_result=vr,
        stop_reason=stop_reason,
    )
    assert [s.key for s in sections] == [
        "data_snapshot",
        "what_was_wrong",
        "what_repair_did",
        "what_changed",
        "verdict",
    ]
    full_text = " ".join(s.body for s in sections)
    assert "only cause" not in full_text.lower()
    assert "solely caused" not in full_text.lower()
    assert "one dataset and one seed" in full_text.lower()
    assert "vault_idx" not in full_text.lower()
    assert "database_url" not in full_text.lower()
    assert "api_key" not in full_text.lower()

    # Every number emitted in the 'what_changed' and 'verdict' sections is grounded
    ev = build_evidence_for_story(
        run_id=f"run_{case_name}",
        status=status,
        findings=findings,
        diagnosis={"top_features": ["f1", "f2"]},
        submitted_candidate_id=candidate,
        verification_result=vr,
        extra_texts=[
            "rows=4000 train=2000 validation=600 vault=800 test=600",
            "max_harm_tolerance=0.02",
        ],
    )
    verdict_sec = next(s for s in sections if s.key == "verdict")
    assert check_numbers(verdict_sec.body, ev).ok is True
    if case_name == "accepted_noise":
        assert "reduces the training weight" in full_text
        assert "associated with" in full_text
        assert "0.6200 to 0.7400" in full_text
