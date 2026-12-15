# Milestone 3 Tracker
Last updated: 2026-12-15 11:30 IST
Current status: Planning complete (`docs/M3_PLAN.md`). Ready to start `M3-A` once open decisions `OD-1` and `OD-2` are confirmed.
Branch: Shiba-m3
Base commit: 00dd407 (merge of PR #2 / M2 final e9e44e8)

## Group Checklist

- [ ] **M3-A** — LLM grounding, number checker & provider switch (`llm/client.py`, `grounding.py`, `number_checker.py`, `tests/test_llm_grounding.py`) — *blocked on OD-1, OD-2*
- [ ] **M3-B** — LangGraph 6-agent workflow & topologies (`agents/state.py`, `events.py`, `nodes.py`, `graph.py`, `tests/test_agents.py`) — *depends on M3-A*
- [ ] **M3-C** — FastAPI real routes, grounded chat & SSE/poll (`api/routes_*.py`, `db/repository.py`, `tests/test_api_sse.py`, `tests/test_e2e_m3.py`) — *depends on M3-B*
- [ ] **M3-D (Phase 1 — Demo Cut Line)** — `frontend/` core 4 views (`StartRun`, `LiveAgentSteps`, `Chat`, `Changes`) + SSE/poll client — *depends on M3-C; OD-3*
- [ ] **M3-D (Phase 2)** — `frontend/` remaining 11 views of 15 — *depends on M3-D Phase 1 (parallelisable with M3-E, M3-F)*
- [ ] **M3-E** — Model-family-switch repair (`repairs/model_switch_repairs.py`, `registry.py`, `tests/test_model_switch_repair.py`) — *parallelisable after M3-A/C*
- [ ] **M3-F** — Real public datasets (UCI Adult, German Credit) & group-aware splits (`data/splits.py`, `benchmark/datasets.py`, tests) — *parallelisable*
- [ ] **M3-G** — Separate `Shiba-m3-accept` experiments branch (held-out seeds `101`/`202`, Verifier unchanged, offline LLM-vs-playbook + `D-M3-*`) — *depends on freeze tag after M3-A/E/F*

## Open Decisions Blocking First Group (`M3-A`)
1. **OD-1:** Confirm LLM stays strictly `explain-only` in runtime/Verifier, with offline LLM-vs-playbook comparison isolated to `M3-G` under a separate `D-M3-*` decision.
2. **OD-2:** Confirm `"ocrax"` uses `openai_compatible` configured via `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` in `.env`.
3. **OD-3** *(blocks `M3-D`)*: Confirm 4-view Minimal-Demo Cut Line before remaining 11 views.
4. **OD-4** *(non-blocking housekeeping)*: Keep or delete vendored `.agents/plugins/ponytail`.
