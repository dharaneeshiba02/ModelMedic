"""Unit tests for deterministic Data Story generation, wording, number checker, and AST boundary."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from modelmedic.explain.data_story import build_data_story
from modelmedic.llm.grounding import EvidenceBlock
from modelmedic.llm.number_checker import check_numbers


def _build_evidence_for_story(
    *,
    run_id: str,
    status: str,
    findings: list[dict[str, Any]] | None = None,
    diagnosis: dict[str, Any] | None = None,
    submitted_candidate_id: str | None = None,
    verification_result: dict[str, Any] | None = None,
    extra_texts: list[str] | None = None,
) -> EvidenceBlock:
    finding_strs: list[str] = []
    for f in findings or []:
        ev = f.get("evidence_numbers") if isinstance(f.get("evidence_numbers"), dict) else {}
        parts = [f"{f.get('failure_type', 'unknown')}"]
        if isinstance(f.get("severity"), (int, float)):
            parts.append(f"severity={f['severity']:.2f}")
        if isinstance(f.get("sample_size"), int):
            parts.append(f"n={f['sample_size']}")
        if isinstance(ev.get("estimated_noise_rate"), (int, float)):
            parts.append(f"noise_rate={float(ev['estimated_noise_rate']) * 100:.1f}%")
        if isinstance(f.get("suspect_row_ids"), list) and f["suspect_row_ids"]:
            parts.append(f"suspect_count={len(f['suspect_row_ids'])}")
        finding_strs.append(" ".join(parts))
    if extra_texts:
        finding_strs.extend(extra_texts)

    ci = (
        verification_result.get("confidence_interval")
        if verification_result and isinstance(verification_result.get("confidence_interval"), dict)
        else {}
    )
    return EvidenceBlock(
        run_id=run_id,
        status=status,
        findings=finding_strs,
        diagnosis_summary=str(diagnosis or ""),
        submitted_repair=submitted_candidate_id or "",
        targeted_gain=(
            float(verification_result["targeted_gain"])
            if verification_result and "targeted_gain" in verification_result
            else None
        ),
        ci_low=float(ci["lower"]) if isinstance(ci.get("lower"), (int, float)) else None,
        ci_high=float(ci["upper"]) if isinstance(ci.get("upper"), (int, float)) else None,
        harm_elsewhere=(
            float(verification_result["harm_elsewhere"])
            if verification_result and "harm_elsewhere" in verification_result
            else None
        ),
        verification_reason=str(verification_result.get("reason", "")) if verification_result else "",
    )


def _imports_matching(directory: Path, prefix: str) -> list[str]:
    hits: list[str] = []
    for py_file in sorted(directory.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == prefix or alias.name.startswith(f"{prefix}."):
                        hits.append(f"{py_file.name}: import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == prefix or node.module.startswith(f"{prefix}."))
            ):
                hits.append(f"{py_file.name}: from {node.module}")
    return hits


def test_explain_and_llm_packages_do_not_import_each_other() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "modelmedic"
    assert _imports_matching(root / "explain", "modelmedic.llm") == []
    assert _imports_matching(root / "llm", "modelmedic.explain") == []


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

    ev = _build_evidence_for_story(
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
