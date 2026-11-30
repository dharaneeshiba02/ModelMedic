# ModelMedic

ModelMedic is an agentic system that takes a trained ML model (`.pkl` sklearn/XGBoost pipeline) plus a CSV dataset, detects model failures, investigates root causes, applies a targeted repair, verifies the repair on a locked vault set, and explains every change through a grounded chatbot and interactive dashboard.

## Start-of-Session Ritual

Read `docs/CONTEXT.md` and `docs/PROGRESS.md` first. At the end of every session, update `docs/PROGRESS.md` and add any new decision to `docs/DECISIONS.md`. At the start of every session, read `docs/M1_TRACKER.md` first and update it after every task.

## Hard Rules

- **Vault isolation:** Vault data is never used to choose or tune a repair.
- **Deterministic verification:** The Verifier is plain code, never an LLM.
- **LLM boundary:** The LLM only explains results and never picks repairs or produces numbers.
- **Zero cost:** Use free tools and free-tier APIs only.
- **Secrets hygiene:** Keep API keys in `.env`, never in the React build or Git.
- **Incremental workflow:** Work on one module at a time and run its tests before moving on.
- **Targeted reading:** Prefer reading specific files over scanning the whole repo.
