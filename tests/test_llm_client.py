"""Tests for M2-LLM OpenAI-compatible client, retries/fallback, key redaction, and guards."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pytest

from modelmedic.data.settings_loader import SettingsError, load_app_settings
from modelmedic.llm import (
    LLMClient,
    LLMResponse,
    LLMUnavailable,
    SlidingWindowRateLimiter,
)


def _write_env(tmp_path: Path, extra_lines: list[str]) -> Path:
    env_file = tmp_path / ".env"
    base = [
        "MEMORY_LIMIT_MB=1024",
        f"DATA_DIR={tmp_path / 'data'}",
        "MLFLOW_URI=./mlruns",
        "DATABASE_URL=mysql+pymysql://user:pw@localhost:3306/modelmedic_test",
    ]
    env_file.write_text("\n".join([*base, *extra_lines]), encoding="utf-8")
    return env_file


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MEMORY_LIMIT_MB",
        "DATA_DIR",
        "MLFLOW_URI",
        "DB_URL",
        "DATABASE_URL",
        "LLM_ENABLED",
        "LLM_PRIMARY_BASE_URL",
        "LLM_PRIMARY_MODEL",
        "LLM_PRIMARY_API_KEY",
        "LLM_FALLBACK_BASE_URL",
        "LLM_FALLBACK_MODEL",
        "LLM_FALLBACK_API_KEY",
        "LLM_TIMEOUT_SEC",
        "LLM_MAX_RETRIES",
        "LLM_MAX_TOKENS",
        "LLM_RATE_LIMIT_RPM",
    ):
        monkeypatch.delenv(key, raising=False)


def test_llm_package_static_vault_source_guard() -> None:
    llm_dir = Path(__file__).resolve().parents[1] / "src" / "modelmedic" / "llm"
    py_files = list(llm_dir.rglob("*.py"))
    assert py_files, "Expected Python modules under src/modelmedic/llm/"
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        assert "SplitName.VAULT" not in text
        assert "vault" not in text.lower(), f"Vault reference found in {py_file}"


def test_llm_disabled_by_default_and_settings_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    default_env = _write_env(tmp_path, [])
    s = load_app_settings(env_file=default_env)
    assert s.llm_enabled is False
    assert s.llm_primary_base_url == "https://integrate.api.nvidia.com/v1"
    assert s.llm_fallback_base_url == "https://api.groq.com/openai/v1"
    assert s.llm_primary_model == ""

    called = False

    def _forbid_call(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    client = LLMClient.from_settings(s, transport=httpx.MockTransport(_forbid_call))
    res = client.chat([{"role": "user", "content": "hi"}])
    assert isinstance(res, LLMUnavailable)
    assert res.provider == "disabled"
    assert not called

    # Enabling without key or model fails validation loudly
    for bad_lines in (
        ["LLM_ENABLED=true", "LLM_PRIMARY_API_KEY=nvapi-test-123"],
        ["LLM_ENABLED=true", "LLM_PRIMARY_MODEL=meta/llama-3.1-8b-instruct"],
        [
            "LLM_ENABLED=true",
            "LLM_PRIMARY_MODEL=meta/llama-3.1-8b-instruct",
            "LLM_PRIMARY_API_KEY=nvapi-test-123",
            "LLM_FALLBACK_MODEL=llama-3.1-8b-instant",
        ],
    ):
        bad_env = _write_env(tmp_path, bad_lines)
        with pytest.raises(SettingsError):
            load_app_settings(env_file=bad_env)


def test_llm_primary_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    env_file = _write_env(
        tmp_path,
        [
            "LLM_ENABLED=true",
            "LLM_PRIMARY_MODEL=test-primary-model",
            "LLM_PRIMARY_API_KEY=nvapi-secret-primary-999",
        ],
    )
    settings = load_app_settings(env_file=env_file)
    seen_urls: list[str] = []
    seen_auth: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_auth.append(request.headers.get("Authorization", ""))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Subgroup drop detected in group=B."}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 7},
            },
        )

    client = LLMClient.from_settings(
        settings, transport=httpx.MockTransport(_handler), retry_backoff_base_sec=0.0
    )
    res = client.chat([{"role": "user", "content": "Explain findings"}])
    assert isinstance(res, LLMResponse)
    assert res.provider == "primary"
    assert res.model == "test-primary-model"
    assert "Subgroup drop" in res.content
    assert res.prompt_tokens == 12
    assert res.completion_tokens == 7
    assert seen_urls == ["https://integrate.api.nvidia.com/v1/chat/completions"]
    assert seen_auth == ["Bearer nvapi-secret-primary-999"]


def test_llm_retries_primary_then_falls_back_to_secondary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_llm_env(monkeypatch)
    env_file = _write_env(
        tmp_path,
        [
            "LLM_ENABLED=true",
            "LLM_MAX_RETRIES=2",
            "LLM_PRIMARY_MODEL=prim-model",
            "LLM_PRIMARY_API_KEY=nvapi-prim-secret-111",
            "LLM_FALLBACK_MODEL=fb-model",
            "LLM_FALLBACK_API_KEY=gsk_fb_secret_222",
        ],
    )
    settings = load_app_settings(env_file=env_file)
    sleeps: list[float] = []
    primary_calls = 0
    fallback_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal primary_calls, fallback_calls
        if "integrate.api.nvidia.com" in str(request.url):
            primary_calls += 1
            if primary_calls == 1:
                return httpx.Response(429, text="rate limit exceeded")
            if primary_calls == 2:
                return httpx.Response(503, text="upstream unavailable")
            raise httpx.ReadTimeout("timed out waiting for primary", request=request)
        fallback_calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Fallback explanation ready."}}]},
        )

    client = LLMClient.from_settings(
        settings,
        transport=httpx.MockTransport(_handler),
        retry_backoff_base_sec=0.1,
        sleep_fn=sleeps.append,
    )
    res = client.chat([{"role": "user", "content": "Summarize"}])
    assert isinstance(res, LLMResponse)
    assert res.provider == "fallback"
    assert res.model == "fb-model"
    assert res.content == "Fallback explanation ready."
    assert primary_calls == 3  # 1 initial + 2 retries
    assert fallback_calls == 1
    assert sleeps == [0.1, 0.2]


def test_llm_both_fail_returns_unavailable_and_redacts_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _clear_llm_env(monkeypatch)
    prim_secret = "nvapi-very-secret-primary-token"
    fb_secret = "gsk_very_secret_fallback_token"
    env_file = _write_env(
        tmp_path,
        [
            "LLM_ENABLED=true",
            "LLM_MAX_RETRIES=1",
            "LLM_PRIMARY_MODEL=prim-model",
            f"LLM_PRIMARY_API_KEY={prim_secret}",
            "LLM_FALLBACK_MODEL=fb-model",
            f"LLM_FALLBACK_API_KEY={fb_secret}",
        ],
    )
    settings = load_app_settings(env_file=env_file)

    def _handler(request: httpx.Request) -> httpx.Response:
        if "integrate.api.nvidia.com" in str(request.url):
            return httpx.Response(500, text=f"bad key {prim_secret} rejected")
        raise httpx.ConnectError(f"failed with Authorization: Bearer {fb_secret}", request=request)

    caplog.set_level(logging.WARNING, logger="modelmedic.llm")
    client = LLMClient.from_settings(
        settings, transport=httpx.MockTransport(_handler), retry_backoff_base_sec=0.0
    )
    res = client.chat([{"role": "user", "content": "Summarize"}])
    assert isinstance(res, LLMUnavailable)
    assert res.provider == "unavailable"
    assert res.attempts == 4  # 2 primary + 2 fallback

    # Secrets must NEVER appear in response, error tuple, safe_summary, or logs
    combined_output = "\n".join([res.reason, *res.errors, caplog.text, str(settings.safe_summary())])
    assert prim_secret not in combined_output
    assert fb_secret not in combined_output
    assert "***" in combined_output


def test_llm_client_rate_limiter_enforces_rpm() -> None:
    clock_now = [0.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return clock_now[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        clock_now[0] += sec

    limiter = SlidingWindowRateLimiter(max_requests_per_minute=2, clock_fn=_clock, sleep_fn=_sleep)
    assert limiter.acquire() == 0.0
    clock_now[0] = 10.0
    assert limiter.acquire() == 0.0
    clock_now[0] = 15.0
    waited = limiter.acquire()
    assert waited == pytest.approx(45.0)
    assert sleeps == [pytest.approx(45.0)]
