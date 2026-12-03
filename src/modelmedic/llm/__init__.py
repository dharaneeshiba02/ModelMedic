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
)

__all__ = [
    "LLMClient",
    "LLMProviderConfig",
    "LLMResponse",
    "LLMResult",
    "LLMUnavailable",
    "SlidingWindowRateLimiter",
    "redact_secrets",
]
