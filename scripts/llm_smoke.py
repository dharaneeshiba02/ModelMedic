"""Manual single-call smoke check for the ModelMedic LLM client.

Run by hand only when `.env` has `LLM_ENABLED=true` and valid API keys/models.
Never runs inside automated test suites; never prints API keys.
"""

from __future__ import annotations

from modelmedic.data.settings_loader import load_app_settings
from modelmedic.llm.client import LLMClient, LLMUnavailable


def main() -> None:
    settings = load_app_settings()
    if not settings.llm_enabled:
        print("LLM is disabled (LLM_ENABLED=false in .env). No network call made.")
        return

    client = LLMClient.from_settings(settings)
    result = client.chat(
        [
            {"role": "system", "content": "Be brief and factual."},
            {"role": "user", "content": "Reply with one sentence confirming connectivity."},
        ]
    )
    if isinstance(result, LLMUnavailable):
        print(f"provider={result.provider} latency={result.latency_sec:.3f}s reason={result.reason[:200]}")
        return
    print(f"provider={result.provider} model={result.model} latency={result.latency_sec:.3f}s")
    print(result.content[:200])


if __name__ == "__main__":
    main()
