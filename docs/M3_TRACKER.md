# Milestone 3 Tracker
Last updated: 2026-12-16 17:00 IST
Current status: `M3-A`, `M3-B`, `M3-C`, and `M3-D1` complete. Next: `M3-E` (Model-family-switch repair).
Branch: Shiba-m3
Base commit: 00dd407 (merge of PR #2 / M2 final e9e44e8)

## Group Checklist (In Order)

- [x] **Cleanup (`OD-4`)** — Delete vendored `.agents/plugins/ponytail/` in a separate commit (`47a3d17`)
- [x] **M3-A** — LLM grounding, number checker, provider switch (`"ocrax"` via `openai_compatible`), static import guard, `D-M3-01`, `AGENTS.md` & `llm-rules.md` provider lists (`tests/test_llm_grounding.py`, hardened: spelled-out/fractions, derived rejection, hostile input sanitization, full `src/` static guard)
- [x] **M3-B** — LangGraph 6-agent workflow & topologies (`agents/`, `Strategist` explain-only, `plain_loop`/`sequential_6`/`parallel_critic`, `tests/test_agents.py`)
- [x] **M3-C** — FastAPI real routes, grounded chat & SSE/poll (`api/routes_*.py`, `scenarios.py`, `schemas.py`, `db/repository.py`, startup interrupted-run recovery, `tests/test_api_sse.py`, `tests/test_e2e_m3.py`)
- [x] **M3-D1 (Demo Cut Line)** — `frontend/` core 4 views (`StartRun`, `LiveAgentSteps`, `Chat`, `Changes`) + SSE/poll client (`frontend/src/test/m3d1.test.tsx`)
- [ ] **M3-E** — Model-family-switch repair (`repairs/model_switch_repairs.py`, `registry.py`, `tests/test_model_switch_repair.py`)
- [ ] **M3-F** — 2 real public datasets (UCI Adult, German Credit) & group-aware splits (`data/splits.py`, `benchmark/datasets.py`, tests)
- [ ] **M3-G** — Separate `Shiba-m3-accept` branch: `fixed_playbook_v3`, net-positive-val-reward gate, larger-vault stratum on seed 42 -> tag `m3-freeze-1` -> user runs seeds `101` & `202` (Verifier unchanged)
- [ ] **M3-H** — One-command demo script (`scripts/demo_m3.py`), README run instructions & sample prepared run (`tests/test_demo_m3.py`)
- [ ] **M3-D2 (Optional — Last)** — `frontend/` remaining 11 views of 15

## Decisions (Resolved)
1. **OD-1:** `explain-only` (LLM never in `verifier/`, `data/splits.py`, `chooser/`, stop rules, repair choice/reranking, or accept/reject).
2. **OD-2:** `"ocrax"` configured as `openai_compatible` via `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` in `.env`.
3. **OD-3:** 4-view Minimal-Demo Cut Line (`M3-D1`) first; remaining 11 views (`M3-D2`) optional last.
4. **OD-4:** Delete vendored `.agents/plugins/ponytail/` in a separate cleanup commit.
