"""OpenAI-compatible HTTP LLM client with retry, fallback, rate limiting, and key redaction.

Safety scope:
    - Disabled by default (`llm_enabled=False`).
    - Reads API keys strictly from `SecretStr` settings; never prints or logs secrets.
    - Intended solely for plain-language explanations and optional baseline comparison;
      never invoked for deterministic verification or stop-rule decisions.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from modelmedic.data.settings_loader import AppSettings

_LOGGER = logging.getLogger("modelmedic.llm")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_KEY_PREFIX_RE = re.compile(r"\b(?:nvapi-|gsk_|sk-|AIza)[A-Za-z0-9._\-]+")
_QUERY_KEY_RE = re.compile(r"([?&](?:api_key|key)=)[^&\s\"']+", re.IGNORECASE)
_HEADER_KEY_RE = re.compile(r"(x-api-key\s*:\s*)[^\s\"']+", re.IGNORECASE)
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_PROVIDER_BASE_URLS: dict[str, str] = {
    "google_ai_studio": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
    "nvidia_nim": "https://integrate.api.nvidia.com/v1",
    "deepseek_flash": "https://api.deepseek.com/v1",
    "ollama": "http://localhost:11434/v1",
}


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Replace any configured API keys, query keys, or bearer tokens in `text` with `***`."""
    cleaned = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "***")
    cleaned = _BEARER_RE.sub(r"\1***", cleaned)
    cleaned = _HEADER_KEY_RE.sub(r"\1***", cleaned)
    cleaned = _QUERY_KEY_RE.sub(r"\1***", cleaned)
    cleaned = _KEY_PREFIX_RE.sub("***", cleaned)
    return cleaned


def resolve_provider_config(settings: AppSettings) -> LLMProviderConfig | None:
    """Resolve primary `LLMProviderConfig` from `AppSettings` without hardcoding custom URLs."""
    provider = settings.llm_provider
    if provider in {"fake", "template"}:
        if (
            settings.llm_primary_api_key is not None
            and settings.llm_primary_model.strip()
            and settings.llm_primary_base_url.strip()
        ):
            return LLMProviderConfig(
                name="primary",
                base_url=settings.llm_primary_base_url.strip(),
                model=settings.llm_primary_model.strip(),
                api_key=settings.llm_primary_api_key,
            )
        return None

    if provider == "openai_compatible":
        base_url = settings.llm_base_url.strip() or settings.llm_primary_base_url.strip()
        model = settings.llm_model.strip() or settings.llm_primary_model.strip()
        api_key = settings.llm_api_key or settings.llm_primary_api_key
        if base_url and model and api_key is not None and api_key.get_secret_value().strip():
            return LLMProviderConfig(
                name="openai_compatible",
                base_url=base_url,
                model=model,
                api_key=api_key,
            )
        return None

    if provider == "ollama":
        base_url = settings.llm_base_url.strip() or _PROVIDER_BASE_URLS["ollama"]
        model = settings.llm_model.strip() or settings.llm_primary_model.strip()
        api_key = settings.llm_api_key or settings.llm_primary_api_key or SecretStr("ollama")
        if base_url and model:
            return LLMProviderConfig(name="ollama", base_url=base_url, model=model, api_key=api_key)
        return None

    preset_keys: dict[str, SecretStr | None] = {
        "google_ai_studio": settings.google_ai_studio_api_key,
        "groq": settings.groq_api_key,
        "nvidia_nim": settings.nvidia_nim_api_key,
        "deepseek_flash": settings.deepseek_api_key,
    }
    base_url = settings.llm_base_url.strip() or _PROVIDER_BASE_URLS.get(
        provider, settings.llm_primary_base_url.strip()
    )
    model = settings.llm_model.strip() or settings.llm_primary_model.strip()
    api_key = preset_keys.get(provider) or settings.llm_api_key or settings.llm_primary_api_key
    if base_url and model and api_key is not None and api_key.get_secret_value().strip():
        return LLMProviderConfig(name=provider, base_url=base_url, model=model, api_key=api_key)
    return None


class LLMProviderConfig(BaseModel):
    """Configuration for a single OpenAI-compatible chat-completion endpoint."""

    model_config = ConfigDict(frozen=True)

    name: str
    base_url: str = Field(min_length=1)
    model: str
    api_key: SecretStr

    def is_configured(self) -> bool:
        return bool(
            self.base_url.strip()
            and self.model.strip()
            and self.api_key.get_secret_value().strip()
        )


class LLMResponse(BaseModel):
    """Successful chat-completion response returned by primary or fallback provider."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[True] = True
    content: str
    provider: str
    model: str
    base_url: str
    latency_sec: float = Field(ge=0.0)
    attempts: int = Field(ge=1)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMUnavailable(BaseModel):
    """Safe fallback result returned when LLM is disabled or all providers fail."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[False] = False
    reason: str
    provider: str = "unavailable"
    latency_sec: float = Field(default=0.0, ge=0.0)
    attempts: int = Field(default=0, ge=0)
    errors: tuple[str, ...] = ()


LLMResult = LLMResponse | LLMUnavailable


class SlidingWindowRateLimiter:
    """Thread-safe client-side sliding-window rate limiter (requests per minute)."""

    def __init__(
        self,
        max_requests_per_minute: int = 20,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_requests_per_minute < 1:
            raise ValueError(f"max_requests_per_minute must be >= 1, got {max_requests_per_minute}")
        self.max_rpm = max_requests_per_minute
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> float:
        """Record one request slot, sleeping if needed to stay within `max_rpm`."""
        waited = 0.0
        with self._lock:
            now = self._clock()
            cutoff = now - 60.0
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_rpm:
                wait_for = max(0.0, (self._timestamps[0] + 60.0) - now)
                if wait_for > 0.0:
                    self._sleep(wait_for)
                    waited += wait_for
                    now = self._clock()
                    cutoff = now - 60.0
                    while self._timestamps and self._timestamps[0] <= cutoff:
                        self._timestamps.popleft()
            self._timestamps.append(now)
        return waited


class LLMClient:
    """OpenAI-compatible HTTP chat-completion client with retries, fallback, and key redaction."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        primary: LLMProviderConfig | None = None,
        fallback: LLMProviderConfig | None = None,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        max_tokens: int = 512,
        rate_limit_rpm: int = 20,
        retry_backoff_base_sec: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.enabled = enabled
        self.primary = primary
        self.fallback = fallback
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.retry_backoff_base_sec = retry_backoff_base_sec
        self._transport = transport
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._limiter = SlidingWindowRateLimiter(
            max_requests_per_minute=rate_limit_rpm,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )

    @classmethod
    def from_settings(
        cls,
        settings: AppSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        retry_backoff_base_sec: float = 0.5,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> LLMClient:
        """Construct an `LLMClient` strictly from validated `AppSettings`."""
        primary_cfg = resolve_provider_config(settings)

        fallback_cfg: LLMProviderConfig | None = None
        if (
            settings.llm_fallback_api_key is not None
            and settings.llm_fallback_model.strip()
            and settings.llm_fallback_base_url.strip()
        ):
            fallback_cfg = LLMProviderConfig(
                name="fallback",
                base_url=settings.llm_fallback_base_url.strip(),
                model=settings.llm_fallback_model.strip(),
                api_key=settings.llm_fallback_api_key,
            )

        return cls(
            enabled=settings.llm_enabled,
            primary=primary_cfg,
            fallback=fallback_cfg,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
            max_tokens=settings.llm_max_tokens,
            rate_limit_rpm=settings.llm_rate_limit_rpm,
            retry_backoff_base_sec=retry_backoff_base_sec,
            transport=transport,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )

    def _active_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self.primary is not None:
            secrets.append(self.primary.api_key.get_secret_value())
        if self.fallback is not None:
            secrets.append(self.fallback.api_key.get_secret_value())
        return tuple(secrets)

    def _call_provider(
        self,
        cfg: LLMProviderConfig,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        secrets: tuple[str, ...],
    ) -> tuple[LLMResponse | None, str | None, int]:
        """Attempt one provider with retries on transient errors; never leaks secrets."""
        endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {cfg.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        last_error: str | None = None
        attempts = 0
        max_attempts = 1 + self.max_retries

        with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
            for attempt_idx in range(max_attempts):
                attempts += 1
                self._limiter.acquire()
                t0 = self._clock()
                try:
                    resp = client.post(endpoint, headers=headers, json=payload)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = redact_secrets(
                        f"{cfg.name} transport error ({type(exc).__name__}): {exc}", secrets
                    )
                    _LOGGER.warning("%s", last_error)
                    if attempt_idx + 1 < max_attempts and self.retry_backoff_base_sec > 0.0:
                        self._sleep(self.retry_backoff_base_sec * (2**attempt_idx))
                    continue
                except Exception as exc:
                    last_error = redact_secrets(
                        f"{cfg.name} unexpected error ({type(exc).__name__}): {exc}", secrets
                    )
                    _LOGGER.warning("%s", last_error)
                    break

                elapsed = max(0.0, self._clock() - t0)
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                        choices = body.get("choices") or []
                        content = str(choices[0]["message"]["content"])
                    except Exception as exc:
                        last_error = redact_secrets(
                            f"{cfg.name} invalid response schema ({type(exc).__name__})", secrets
                        )
                        _LOGGER.warning("%s", last_error)
                        break

                    usage = body.get("usage") or {}
                    prompt_toks = usage.get("prompt_tokens")
                    comp_toks = usage.get("completion_tokens")
                    return (
                        LLMResponse(
                            content=content,
                            provider=cfg.name,
                            model=cfg.model,
                            base_url=cfg.base_url,
                            latency_sec=round(elapsed, 6),
                            attempts=attempts,
                            prompt_tokens=int(prompt_toks) if prompt_toks is not None else None,
                            completion_tokens=int(comp_toks) if comp_toks is not None else None,
                        ),
                        None,
                        attempts,
                    )

                body_preview = redact_secrets(resp.text[:200], secrets)
                last_error = f"{cfg.name} HTTP {resp.status_code}: {body_preview}"
                _LOGGER.warning("%s", last_error)
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt_idx + 1 < max_attempts:
                    if self.retry_backoff_base_sec > 0.0:
                        self._sleep(self.retry_backoff_base_sec * (2**attempt_idx))
                    continue
                break

        return None, last_error or f"{cfg.name} failed", attempts

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> LLMResult:
        """Send chat-completion request with primary-then-fallback routing; never raises."""
        if not self.enabled:
            return LLMUnavailable(
                reason="LLM is disabled by configuration (llm_enabled=False).",
                provider="disabled",
                latency_sec=0.0,
                attempts=0,
            )

        secrets = self._active_secrets()
        resolved_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        t_total = self._clock()
        total_attempts = 0
        errors: list[str] = []

        providers = [p for p in (self.primary, self.fallback) if p is not None and p.is_configured()]
        if not providers:
            return LLMUnavailable(
                reason="No configured LLM provider credentials or models.",
                provider="unavailable",
                latency_sec=0.0,
                attempts=0,
            )

        for cfg in providers:
            resp, err, used_attempts = self._call_provider(
                cfg,
                messages,
                max_tokens=resolved_max_tokens,
                temperature=temperature,
                secrets=secrets,
            )
            total_attempts += used_attempts
            if resp is not None:
                return resp
            if err is not None:
                errors.append(redact_secrets(err, secrets))

        elapsed_total = max(0.0, self._clock() - t_total)
        joined = redact_secrets("; ".join(errors) or "All configured LLM providers failed.", secrets)
        return LLMUnavailable(
            reason=joined,
            provider="unavailable",
            latency_sec=round(elapsed_total, 6),
            attempts=total_attempts,
            errors=tuple(errors),
        )
