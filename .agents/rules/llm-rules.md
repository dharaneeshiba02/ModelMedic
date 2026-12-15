---
trigger: model_decision
description: Rules for the LLM provider switch, chatbot grounding and number checker. Read when touching llm/, the chat endpoint or reports.
---

# LLM & Grounding Rules

- **Single Provider Switch:** All LLM calls go through one provider switch in `llm/client.py` (under `src/modelmedic/llm/client.py`), configured via `.env`:
  `google_ai_studio | groq | nvidia_nim | deepseek_flash | ollama | openai_compatible | fake | template` (`"ocrax"` and any OpenAI-style endpoint use `openai_compatible` with `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` in `.env`).
- **Testing:** Always use the `fake` LLM provider in all automated tests; never make live API calls in tests.
- **Strict Grounding:** Chat answers and generated reports must use **only** the saved run evidence block from SQLite/MLflow logs.
- **Number Checker:** A deterministic number checker must parse every LLM response and reject any numeric figure not present in the saved run logs.
- **Rate-Limit Fallback:** On API rate limit or transient error, retry once, then fall back cleanly to the `template` message.
- **Data Privacy:** Only public dataset metadata and logged aggregate metrics are sent to hosted LLM APIs—never raw sensitive user rows or secrets.
