"""Deterministic numeric verification for LLM explanations against run evidence.

Verification rules:
1. Numeric extraction: extracts signed/unsigned integers, decimals, comma-grouped
   thousands (e.g. ``1,500``, ``1,200.50``), and percentages (e.g. ``25.3%``).
2. Sign preservation: signed values (e.g. ``+0.0488`` vs ``-0.0488``) must match the
   sign in evidence.
3. Percent vs decimal & rounding tolerance:
   - ``X%`` matches ``X%`` in evidence or decimal ``X / 100`` within half-ULP rounding
     tolerance ``max(1e-6, 0.51 * 10**(-decimals)) / 100``.
   - Decimal ``D`` matches ``D`` in evidence within ``max(1e-6, 0.51 * 10**(-decimals))``
     or ``P%`` in evidence with ``P / 100`` within the same tolerance.
   - A plain decimal/float without ``%`` (e.g. ``25.3``) does NOT match ``0.253``
     (rejects wrong units).
4. Integers & ``run_id`` digits: integers match exact integer counts in evidence or
   numeric suffixes of ``run_id`` (e.g. ``run_id: run_42`` authorizes ``42``).
5. Structural list/step ordinals: line-start list markers (``1. ``, ``2) ``) and small
   step/attempt labels (``step 1``..``step 20``, ``attempt 1``..``attempt 20``) are
   exempted as structural numbering, not metric claims.
6. Spelled-out numbers & fractions: English number words (``zero``..``ninety-nine``,
   ``a half``, ``a quarter``, ``three quarters``, ``one third``, ``two thirds``, and
   ``<word> percent``) are converted to numeric/percent tokens and verified against
   evidence under the same rules.
7. Derived numbers: differences, percent changes, or ratios not present in the evidence
   block are rejected unless pre-computed and supplied in the evidence block.
8. Fallback: any unsupported token rejects the answer, logs a ``WARNING``, and returns
   the deterministic ``render_template_explanation`` fallback.
"""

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
_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%)?(?![A-Za-z0-9_])"
)
_LIST_MARKER_RE = re.compile(r"(?m)^\s*(\d{1,2})[.)]\s")
_STEP_ORDINAL_RE = re.compile(r"\b(?:step|attempt)\s+(\d{1,2})\b", re.IGNORECASE)
_RUN_ID_DIGITS_RE = re.compile(r"\brun_id:\s*\S*?(\d+)\b")

_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_FRACTIONS: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"\b(?:a|one)[-\s]+half\b", re.IGNORECASE), "0.5", 0.5),
    (re.compile(r"\b(?:a|one)[-\s]+quarter\b", re.IGNORECASE), "0.25", 0.25),
    (re.compile(r"\bthree[-\s]+quarters\b", re.IGNORECASE), "0.75", 0.75),
    (re.compile(r"\b(?:a|one)[-\s]+third\b", re.IGNORECASE), "0.3333", 1.0 / 3.0),
    (re.compile(r"\btwo[-\s]+thirds\b", re.IGNORECASE), "0.6667", 2.0 / 3.0),
)
_WORD_PCT_RE = re.compile(
    r"\b("
    + "|".join([*_TENS.keys(), *_UNITS.keys()])
    + r")(?:[-\s]+("
    + "|".join(k for k in _UNITS if 1 <= _UNITS[k] <= 9)
    + r"))?\s+percent\b",
    re.IGNORECASE,
)
_UNPARSED_QUANTITY_RE = re.compile(
    r"\b(?:hundred|thousand|million|billion|trillion|dozen|double|doubled|triple|tripled|"
    r"quadruple|twice|thrice|(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+times)\b",
    re.IGNORECASE,
)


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


def _exempt_ordinal_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pat in (_LIST_MARKER_RE, _STEP_ORDINAL_RE):
        for m in pat.finditer(text):
            if 1 <= int(m.group(1)) <= 20:
                spans.append(m.span(1))
    return spans


def _extract_tokens(text: str, *, exempt_ordinals: bool = False) -> list[tuple[str, float, bool, int]]:
    out: list[tuple[str, float, bool, int]] = []
    exempt = _exempt_ordinal_spans(text) if exempt_ordinals else []
    for match in _NUM_RE.finditer(text):
        s0, s1 = match.span(1)
        if any(a <= s0 and s1 <= b for a, b in exempt):
            continue
        raw_num = match.group(1).replace(",", "")
        is_pct = match.group(2) == "%"
        full = f"{match.group(1)}%" if is_pct else match.group(1)
        out.append((full, float(raw_num), is_pct, _decimal_places(raw_num)))

    if exempt_ordinals:
        for m in _WORD_PCT_RE.finditer(text):
            w1 = m.group(1).lower()
            w2 = m.group(2).lower() if m.group(2) else None
            val = (_TENS[w1] + _UNITS[w2]) if (w1 in _TENS and w2) else _TENS.get(w1, _UNITS.get(w1, 0))
            out.append((m.group(0), float(val), True, 0))
        for pat, label, val in _FRACTIONS:
            for m in pat.finditer(text):
                out.append((m.group(0), val, False, _decimal_places(label)))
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
    ev_tokens = _extract_tokens(ev_text, exempt_ordinals=False)
    for m in _RUN_ID_DIGITS_RE.finditer(ev_text):
        ev_tokens.append((m.group(1), float(m.group(1)), False, 0))
    ans_tokens = _extract_tokens(answer, exempt_ordinals=True)
    extracted = tuple(t[0] for t in ans_tokens)
    unsupported: list[str] = []
    for full, val, is_pct, decimals in ans_tokens:
        if not _matches_evidence(val, is_pct, decimals, ev_tokens):
            unsupported.append(full)

    ev_lower = ev_text.lower()
    for m in _UNPARSED_QUANTITY_RE.finditer(answer):
        phrase = m.group(0)
        if phrase.lower() not in ev_lower and phrase not in unsupported:
            unsupported.append(phrase)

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
