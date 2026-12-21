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
    """Deterministic intent-aware template explanation citing only numbers stored in `evidence`."""
    q = question.strip().lower()
    metric_txt = ""
    if evidence.targeted_gain is not None:
        metric_txt = f"Verified targeted gain: {evidence.targeted_gain:+.4f}"
        if evidence.ci_low is not None and evidence.ci_high is not None:
            metric_txt += f" (95% CI [{evidence.ci_low:+.4f}, {evidence.ci_high:+.4f}])"
        if evidence.harm_elsewhere is not None:
            metric_txt += f", harm_elsewhere: {evidence.harm_elsewhere:.4f}"
        metric_txt += "."

    def _full_summary() -> str:
        parts = [f"Run {evidence.run_id} finished with status {evidence.status}."]
        if evidence.findings:
            parts.append("Findings: " + "; ".join(evidence.findings) + ".")
        if evidence.diagnosis_summary:
            parts.append(f"Diagnosis: {evidence.diagnosis_summary}.")
        if evidence.submitted_repair:
            parts.append(f"Submitted repair: {evidence.submitted_repair}.")
        if metric_txt:
            parts.append(metric_txt)
        if evidence.verification_reason:
            parts.append(f"Verification note: {evidence.verification_reason}.")
        return " ".join(parts)

    if not q or any(
        k in q for k in ("summarize", "summary", "overview", "explain", "what happened", "tell me about")
    ):
        return _full_summary()

    suffix = "(Deterministic template response grounded in logged run evidence.)"

    if any(
        k in q
        for k in (
            "why",
            "accept",
            "reject",
            "verdict",
            "approve",
            "decision",
            "accuracy improve",
        )
    ):
        parts = [f"Run {evidence.run_id} ended with status {evidence.status}."]
        if evidence.verification_reason:
            parts.append(f"Verification note: {evidence.verification_reason}.")
        if metric_txt:
            parts.append(metric_txt)
        if evidence.submitted_repair:
            parts.append(f"Submitted repair: {evidence.submitted_repair}.")
        parts.append(suffix)
        return " ".join(parts)

    if any(k in q for k in ("repair", "fix", "tried", "action", "patch")):
        parts = [f"Run {evidence.run_id} (status {evidence.status}):"]
        if evidence.submitted_repair:
            parts.append(f"Submitted repair was {evidence.submitted_repair}.")
        else:
            parts.append("No repair candidate was submitted.")
        if metric_txt:
            parts.append(metric_txt)
        parts.append(suffix)
        return " ".join(parts)

    if any(k in q for k in ("harm", "hurt", "damage", "worse", "regress")):
        parts = [f"Run {evidence.run_id} harm check:"]
        if evidence.harm_elsewhere is not None:
            parts.append(f"harm_elsewhere: {evidence.harm_elsewhere:.4f}.")
        else:
            parts.append("No verification harm metric was recorded for this run.")
        if evidence.verification_reason:
            parts.append(f"Verification note: {evidence.verification_reason}.")
        parts.append(suffix)
        return " ".join(parts)

    if any(k in q for k in ("better", "gain", "improv", "evaluat", "verif", "metric", "score", "ci")):
        parts = [f"Run {evidence.run_id} evaluation:"]
        if metric_txt:
            parts.append(metric_txt)
        else:
            parts.append("No verification metrics were recorded for this run.")
        if evidence.verification_reason:
            parts.append(f"Verification note: {evidence.verification_reason}.")
        parts.append(suffix)
        return " ".join(parts)

    if any(k in q for k in ("agent", "pipeline", "step", "inspector", "investigator", "strategist", "fixer", "critic")):
        return (
            f"Run {evidence.run_id} uses deterministic pipeline agents: Inspector (detectors), "
            "Investigator (diagnostics), Strategist (explains chooser selection), Fixer (applies repairs), "
            "Critic (pre-verification checks), and Verifier (single-use aggregate verification). "
            f"Final status: {evidence.status}. {suffix}"
        )

    if any(k in q for k in ("data", "split", "dataset", "row", "sample")):
        parts = [f"Run {evidence.run_id} dataset summary:"]
        if evidence.diagnosis_summary:
            parts.append(f"Diagnosis: {evidence.diagnosis_summary}.")
        if evidence.findings:
            parts.append("Findings: " + "; ".join(evidence.findings) + ".")
        parts.append("Raw holdout rows are never exposed. " + suffix)
        return " ".join(parts)

    if any(k in q for k in ("wrong", "fail", "model", "finding", "detect", "diagnos", "noise", "shift", "subgroup")):
        parts = [f"Run {evidence.run_id} findings and diagnosis:"]
        if evidence.findings:
            parts.append("Findings: " + "; ".join(evidence.findings) + ".")
        else:
            parts.append("No failures were flagged by detectors.")
        if evidence.diagnosis_summary:
            parts.append(f"Diagnosis: {evidence.diagnosis_summary}.")
        parts.append(suffix)
        return " ".join(parts)

    return (
        "I can only answer about this run's evidence. Try asking: "
        "why it was accepted or rejected, which repair was tried, how much better it is, "
        "whether any group was harmed, what was wrong with the model, or what data was used."
    )
