"""Evidence-block builder and deterministic template fallback for explain-only LLM calls."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from modelmedic.llm.client import redact_secrets


class EvidenceBlock(BaseModel):
    """Allowlisted aggregate run evidence passed to grounded LLM explanations."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    status: str
    findings: tuple[str, ...] = ()
    diagnosis_summary: str = ""
    repairs_tried: tuple[str, ...] = ()
    submitted_repair: str | None = None
    accepted: bool = False
    targeted_gain: float | None = None
    harm_elsewhere: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    target_group: str | None = None
    target_size: int | None = None
    verification_reason: str = ""


def _clean_text(value: Any, secrets: Sequence[str] = ()) -> str:
    return redact_secrets(str(value or "").strip(), secrets)


def build_evidence_block(
    *,
    run_id: str | int,
    status: str,
    findings: Sequence[str] = (),
    diagnosis_summary: str = "",
    repairs_tried: Sequence[str] = (),
    submitted_repair: str | None = None,
    accepted: bool = False,
    targeted_gain: float | None = None,
    harm_elsewhere: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    target_group: str | None = None,
    target_size: int | None = None,
    verification_reason: str = "",
    secrets: Sequence[str] = (),
) -> EvidenceBlock:
    """Build an allowlisted `EvidenceBlock` containing aggregates and metadata only."""
    return EvidenceBlock(
        run_id=_clean_text(run_id, secrets),
        status=_clean_text(status, secrets),
        findings=tuple(_clean_text(f, secrets) for f in findings if f.strip()),
        diagnosis_summary=_clean_text(diagnosis_summary, secrets),
        repairs_tried=tuple(_clean_text(r, secrets) for r in repairs_tried if r.strip()),
        submitted_repair=_clean_text(submitted_repair, secrets) if submitted_repair else None,
        accepted=accepted,
        targeted_gain=targeted_gain,
        harm_elsewhere=harm_elsewhere,
        ci_low=ci_low,
        ci_high=ci_high,
        target_group=_clean_text(target_group, secrets) if target_group else None,
        target_size=target_size,
        verification_reason=_clean_text(verification_reason, secrets),
    )


def format_evidence_text(evidence: EvidenceBlock) -> str:
    """Format `EvidenceBlock` into a deterministic text block for prompting and verification."""
    lines = [
        f"run_id: {evidence.run_id}",
        f"status: {evidence.status}",
        f"accepted: {evidence.accepted}",
    ]
    if evidence.findings:
        lines.append("findings: " + "; ".join(evidence.findings))
    if evidence.diagnosis_summary:
        lines.append(f"diagnosis: {evidence.diagnosis_summary}")
    if evidence.repairs_tried:
        lines.append("repairs_tried: " + "; ".join(evidence.repairs_tried))
    if evidence.submitted_repair:
        lines.append(f"submitted_repair: {evidence.submitted_repair}")
    if evidence.target_group is not None:
        lines.append(f"target_group: {evidence.target_group}")
    if evidence.target_size is not None:
        lines.append(f"target_size: {evidence.target_size}")
    if evidence.targeted_gain is not None:
        lines.append(f"targeted_gain: {evidence.targeted_gain:.4f}")
    if evidence.harm_elsewhere is not None:
        lines.append(f"harm_elsewhere: {evidence.harm_elsewhere:.4f}")
    if evidence.ci_low is not None and evidence.ci_high is not None:
        lines.append(f"95% CI: [{evidence.ci_low:.4f}, {evidence.ci_high:.4f}]")
    if evidence.verification_reason:
        lines.append(f"verification_reason: {evidence.verification_reason}")
    return "\n".join(lines)


def build_grounded_messages(
    evidence: EvidenceBlock,
    question: str,
    *,
    secrets: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Build chat messages containing strictly the evidence block and user question."""
    safe_q = _clean_text(question, secrets)
    ev_text = format_evidence_text(evidence)
    return [
        {
            "role": "system",
            "content": (
                "You are ModelMedic Chat Assistant. Explain the run strictly using the "
                "EVIDENCE_BLOCK below. Cite only exact numbers and facts present in "
                "EVIDENCE_BLOCK. Never invent metrics, rows, or repair recommendations."
            ),
        },
        {
            "role": "user",
            "content": f"EVIDENCE_BLOCK:\n{ev_text}\n\nQUESTION:\n{safe_q}",
        },
    ]


def render_template_explanation(evidence: EvidenceBlock, question: str = "") -> str:
    """Deterministic template explanation citing only numbers stored in `evidence`."""
    parts = [f"Run {evidence.run_id} finished with status {evidence.status}."]
    if evidence.findings:
        parts.append("Findings: " + "; ".join(evidence.findings) + ".")
    if evidence.diagnosis_summary:
        parts.append(f"Diagnosis: {evidence.diagnosis_summary}.")
    if evidence.submitted_repair:
        parts.append(f"Submitted repair: {evidence.submitted_repair}.")
    if evidence.targeted_gain is not None:
        metric_txt = f"Verified targeted gain: {evidence.targeted_gain:+.4f}"
        if evidence.ci_low is not None and evidence.ci_high is not None:
            metric_txt += f" (95% CI [{evidence.ci_low:+.4f}, {evidence.ci_high:+.4f}])"
        if evidence.harm_elsewhere is not None:
            metric_txt += f", harm_elsewhere: {evidence.harm_elsewhere:.4f}"
        parts.append(metric_txt + ".")
    if evidence.verification_reason:
        parts.append(f"Verification note: {evidence.verification_reason}.")
    if question.strip():
        parts.append("(Deterministic template response grounded in logged run evidence.)")
    return " ".join(parts)
