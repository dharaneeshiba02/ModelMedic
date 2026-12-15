"""Deterministic numeric verification for LLM explanations against run evidence."""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, ConfigDict

from modelmedic.data.settings_loader import AppSettings
from modelmedic.llm.client import LLMClient, LLMResponse
from modelmedic.llm.grounding import (
    EvidenceBlock,
    build_grounded_messages,
    format_evidence_text,
    render_template_explanation,
)

_LOGGER = logging.getLogger("modelmedic.llm.number_checker")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)(%)?(?![A-Za-z0-9_])")


class NumberCheckResult(BaseModel):
    """Result of deterministic numeric verification against logged evidence."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    extracted_numbers: tuple[str, ...] = ()
    unsupported_numbers: tuple[str, ...] = ()
    reason: str = ""


class GroundedExplainResult(BaseModel):
    """Final grounded explanation returned after provider call, number check, and fallback."""

    model_config = ConfigDict(frozen=True)

    text: str
    provider: str
    fallback_used: bool
    number_check: NumberCheckResult


def _decimal_places(num_str: str) -> int:
    if "." not in num_str:
        return 0
    return len(num_str.split(".", 1)[1])


def _extract_tokens(text: str) -> list[tuple[str, float, bool, int]]:
    out: list[tuple[str, float, bool, int]] = []
    for match in _NUM_RE.finditer(text):
        raw_num, pct = match.group(1), match.group(2)
        is_pct = pct == "%"
        full = f"{raw_num}%" if is_pct else raw_num
        out.append((full, float(raw_num), is_pct, _decimal_places(raw_num)))
    return out


def _matches_evidence(
    val: float,
    is_pct: bool,
    decimals: int,
    ev_tokens: list[tuple[str, float, bool, int]],
) -> bool:
    if is_pct:
        tol_pct = max(1e-6, 0.51 * (10.0 ** (-decimals)))
        tol_dec = tol_pct / 100.0
        target_dec = val / 100.0
        for _, ev_val, ev_pct, _ in ev_tokens:
            if ev_pct and abs(val - ev_val) <= tol_pct:
                return True
            if not ev_pct and abs(target_dec - ev_val) <= tol_dec:
                return True
            if not ev_pct and abs(val - ev_val) <= tol_pct:
                return True
        return False

    if decimals == 0:
        for _, ev_val, ev_pct, ev_dec in ev_tokens:
            if not ev_pct and ev_dec == 0 and round(val) == round(ev_val):
                return True
        return False

    tol = max(1e-6, 0.51 * (10.0 ** (-decimals)))
    for _, ev_val, ev_pct, _ in ev_tokens:
        if ev_pct and abs(val - (ev_val / 100.0)) <= tol:
            return True
        if not ev_pct and abs(val - ev_val) <= tol:
            return True
    return False


def check_numbers(answer: str, evidence: EvidenceBlock | str) -> NumberCheckResult:
    """Verify every numeric figure in `answer` is supported by `evidence`."""
    ev_text = format_evidence_text(evidence) if isinstance(evidence, EvidenceBlock) else evidence
    ev_tokens = _extract_tokens(ev_text)
    ans_tokens = _extract_tokens(answer)
    extracted = tuple(t[0] for t in ans_tokens)
    unsupported: list[str] = []
    for full, val, is_pct, decimals in ans_tokens:
        if not _matches_evidence(val, is_pct, decimals, ev_tokens):
            unsupported.append(full)

    if unsupported:
        return NumberCheckResult(
            ok=False,
            extracted_numbers=extracted,
            unsupported_numbers=tuple(unsupported),
            reason=f"Unsupported numbers not found in evidence: {list(unsupported)}",
        )
    return NumberCheckResult(
        ok=True,
        extracted_numbers=extracted,
        unsupported_numbers=(),
        reason="All numbers verified against evidence.",
    )


def verify_and_fallback(
    answer: str,
    evidence: EvidenceBlock,
    question: str = "",
) -> tuple[str, NumberCheckResult]:
    """Return `answer` if all numbers verify, else log and fall back to deterministic template."""
    res = check_numbers(answer, evidence)
    if res.ok:
        return answer, res
    _LOGGER.warning(
        "LLM response rejected by number_checker for run_id=%s; unsupported=%s",
        evidence.run_id,
        res.unsupported_numbers,
    )
    return render_template_explanation(evidence, question), res


def explain_run(
    evidence: EvidenceBlock,
    question: str,
    *,
    settings: AppSettings | None = None,
    client: LLMClient | None = None,
    fake_response: str | None = None,
) -> GroundedExplainResult:
    """Generate an explain-only grounded answer with retry-once and template fallback."""
    provider_name = settings.llm_provider if settings is not None else "template"

    if fake_response is not None:
        checked_text, check_res = verify_and_fallback(fake_response, evidence, question)
        return GroundedExplainResult(
            text=checked_text,
            provider="template" if not check_res.ok else "fake",
            fallback_used=not check_res.ok,
            number_check=check_res,
        )

    if provider_name in {"fake", "template"} or settings is None or not settings.llm_enabled:
        tmpl = render_template_explanation(evidence, question)
        check_res = check_numbers(tmpl, evidence)
        return GroundedExplainResult(
            text=tmpl,
            provider="template" if provider_name != "fake" else "fake",
            fallback_used=False,
            number_check=check_res,
        )

    active_client = client or LLMClient.from_settings(settings)
    messages = build_grounded_messages(evidence, question)
    raw = active_client.chat(messages)
    if not isinstance(raw, LLMResponse):
        _LOGGER.warning("LLM provider unavailable (%s); falling back to template.", raw.reason)
        tmpl = render_template_explanation(evidence, question)
        return GroundedExplainResult(
            text=tmpl,
            provider="template",
            fallback_used=True,
            number_check=check_numbers(tmpl, evidence),
        )

    checked_text, check_res = verify_and_fallback(raw.content, evidence, question)
    return GroundedExplainResult(
        text=checked_text,
        provider=raw.provider if check_res.ok else "template",
        fallback_used=not check_res.ok,
        number_check=check_res,
    )
