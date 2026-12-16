"""Provider-agnostic OpenAI-compatible LLM client for ModelMedic.

The LLM is disabled by default and is used strictly for plain-language explanations
and the optional chooser baseline slot — never in verification, stop rules, or repair gating.
"""

from modelmedic.llm.client import (
    LLMClient,
    LLMProviderConfig,
    LLMResponse,
    LLMResult,
    LLMUnavailable,
    SlidingWindowRateLimiter,
    redact_secrets,
    resolve_provider_config,
)
from modelmedic.llm.grounding import (
    EvidenceBlock,
    build_evidence_block,
    build_grounded_messages,
    format_evidence_text,
    render_template_explanation,
    sanitize_untrusted_text,
)
from modelmedic.llm.number_checker import (
    GroundedExplainResult,
    NumberCheckResult,
    check_numbers,
    explain_run,
    verify_and_fallback,
)

__all__ = [
    "EvidenceBlock",
    "GroundedExplainResult",
    "LLMClient",
    "LLMProviderConfig",
    "LLMResponse",
    "LLMResult",
    "LLMUnavailable",
    "NumberCheckResult",
    "SlidingWindowRateLimiter",
    "build_evidence_block",
    "build_grounded_messages",
    "check_numbers",
    "explain_run",
    "format_evidence_text",
    "redact_secrets",
    "render_template_explanation",
    "resolve_provider_config",
    "sanitize_untrusted_text",
    "verify_and_fallback",
]
