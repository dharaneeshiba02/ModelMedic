"""Evidence-block builder, input sanitization, and template fallback for explain-only LLM calls."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from modelmedic.llm.client import redact_secrets

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"[\r\n\t]+|\s{2,}")
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior)\s+instructions?", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"(?:^|\b)(?:system|assistant|developer)\s*:", re.IGNORECASE),
    re.compile(r"<\|im_(?:start|end)\|>", re.IGNORECASE),
    re.compile(r"###\s*instruction", re.IGNORECASE),
)


def sanitize_untrusted_text(
    value: Any,
    *,
    max_len: int = 200,
    secrets: Sequence[str] = (),
) -> str:
    """Redact secrets, strip control/newline chars, neutralize prompt-injection text, and cap length."""
    text = redact_secrets(str(value or ""), secrets)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    for pat in _INJECTION_PATTERNS:
        text = pat.sub("[filtered]", text)
    if len(text) > max_len:
        text = text[:max_len].rstrip()
    return text


class EvidenceBlock(BaseModel):
    """Allowlisted aggregate run evidence passed to grounded LLM explanations."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    status: str
    dataset_name: str | None = None
    column_names: tuple[str, ...] = ()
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


def build_evidence_block(
    *,
    run_id: str | int,
    status: str,
    dataset_name: str | None = None,
    column_names: Sequence[str] = (),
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
    """Build an allowlisted, sanitized `EvidenceBlock` containing aggregates and metadata only."""
    clean_cols = tuple(
        c for c in (sanitize_untrusted_text(col, max_len=120, secrets=secrets) for col in column_names) if c
    )
    clean_findings = tuple(
        f for f in (sanitize_untrusted_text(item, max_len=300, secrets=secrets) for item in findings) if f
    )
    clean_repairs = tuple(
        r for r in (sanitize_untrusted_text(item, max_len=120, secrets=secrets) for item in repairs_tried) if r
    )
    return EvidenceBlock(
        run_id=sanitize_untrusted_text(run_id, max_len=120, secrets=secrets),
        status=sanitize_untrusted_text(status, max_len=120, secrets=secrets),
        dataset_name=(
            sanitize_untrusted_text(dataset_name, max_len=120, secrets=secrets)
            if dataset_name
            else None
        ),
        column_names=clean_cols,
        findings=clean_findings,
        diagnosis_summary=sanitize_untrusted_text(diagnosis_summary, max_len=400, secrets=secrets),
        repairs_tried=clean_repairs,
        submitted_repair=(
            sanitize_untrusted_text(submitted_repair, max_len=120, secrets=secrets)
            if submitted_repair
            else None
        ),
        accepted=accepted,
        targeted_gain=targeted_gain,
        harm_elsewhere=harm_elsewhere,
        ci_low=ci_low,
        ci_high=ci_high,
        target_group=(
            sanitize_untrusted_text(target_group, max_len=120, secrets=secrets)
            if target_group
            else None
        ),
        target_size=target_size,
        verification_reason=sanitize_untrusted_text(
            verification_reason, max_len=400, secrets=secrets
        ),
    )


def format_evidence_text(evidence: EvidenceBlock) -> str:
    """Format `EvidenceBlock` into a deterministic text block for prompting and verification."""
    lines = [
        f"run_id: {evidence.run_id}",
        f"status: {evidence.status}",
        f"accepted: {evidence.accepted}",
    ]
    if evidence.dataset_name:
        lines.append(f"dataset: {evidence.dataset_name}")
    if evidence.column_names:
        lines.append("columns: " + ", ".join(evidence.column_names))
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
    safe_q = sanitize_untrusted_text(question, max_len=1000, secrets=secrets)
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
