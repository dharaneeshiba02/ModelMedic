# ModelMedic / RECLAIM — Milestone 3 Implementation Plan

> **Branch:** `Shiba-m3` (includes M2 final `e9e44e8` via merge commit `00dd407`)  
> **Rule:** Planning document only. Follow `AGENTS.md`, `.agents/rules/llm-rules.md`, and `.agents/rules/project-context.md`.

---

## 1. Scope & Demo Cut Line

### In Scope for Milestone 3
- **(a) LLM Layer (Explain-Only):** Expand `src/modelmedic/llm/` with a single provider switch (`google_ai_studio`, `groq`, `nvidia_nim`, `deepseek_flash`, `ollama`, `openai_compatible` for `"ocrax"`, `fake`, `template`), strict evidence-block grounding (`grounding.py`), deterministic numeric verification (`number_checker.py`), and retry-once then `template` fallback.
- **(b) LangGraph 6-Agent Workflow:** `src/modelmedic/agents/` (`Inspector`, `Investigator`, `Strategist`, `Fixer`, `Verifier`, `Chat Assistant`) emitting real `RunEvent`s to `EventBus` / `steps`, supporting `plain_loop`, `sequential_6`, and `parallel_critic`.
- **(c) Real FastAPI Routes:** Replace all `501` stubs in `src/modelmedic/api/routes_*.py` with DB-backed endpoints, SSE (`Last-Event-ID`) + polling fallback, and grounded `POST/GET /api/runs/{run_id}/chat`.
- **(d) Frontend (`frontend/`) with Minimal-Demo Cut Line:**
  - **Cut Line (must ship first):** `Start Run`, `Live Agent Steps`, `Chat`, `Changes` (plus typed REST/SSE+poll client and `"Replay of run #N"` banner).
  - **Post-Cut Line (only after Cut Line works end-to-end):** remaining 11 views of the 15 (`Detector Scores`, `Diagnostics Results`, `Group Comparison`, `Repair Attempts`, `Chooser Compare`, `Benchmark Explorer`, `Scaling Curves`, `Run History`, `Approvals`, `Model/Adapter Registry`, `Settings`).
- **(e) Model-Family-Switch Repair:** New repair in `src/modelmedic/repairs/` escalating from misspecified linear models (e.g., `logreg`) to tree/boosted families when `clean, misspecified` or cross-group trade-offs occur.
- **(f) Real Public Datasets & Group-Aware Splits:** Loaders for public tabular datasets (e.g., UCI Adult, German Credit) and deterministic group-aware 4-way splits (`group_column` / entity-grouped splitting) in `data/splits.py`.
- **(g) Separate Experiments Branch (`Shiba-m3-accept`):** Branched from a `Shiba-m3` freeze tag to study accept-rate improvements on held-out seeds `101` and `202` (with **Verifier unchanged**) and an offline LLM-vs-playbook comparison documented in a separate `D-M3-*` decision record.

---

## 2. Hard Rules (Non-Negotiable)

1. **LLM Boundary:** The LLM **never** appears in the Verifier, stop rules, vault access, repair choice, or accept/reject decisions. It only explains logged evidence (any offline LLM-vs-playbook comparison requires a separate `D-M3-*` decision record and remains isolated from production verification).
2. **Vault Isolation:** `SplitName.VAULT` is read **once per `run_id`** by `verify_repair` only, with `candidate_fingerprint` binding.
3. **Secrets Hygiene:** API keys, `DATABASE_URL`, and `MYSQL_TEST_URL` live only in `.env` on the backend; never in `frontend/`, logs, events, or Git.
4. **MySQL 8 Runtime:** MySQL 8 is required for all runtime paths (`api`, `agents`, `pipeline`, `scripts`); SQLite is strictly for isolated unit tests.
5. **Real Progress Only:** Every spinner/progress bar in `frontend/` must consume real backend `RunEvent`s from `steps` / `EventBus`; zero fake timers.
6. **Execution Discipline:** Agents run only fast hermetic unit/contract tests (`fake`/`template` LLM, no network). Long jobs (`-m slow`, benchmarks, scaling runs) are run by the user in his own terminal with log files under `logs/` or `data/benchmarks/`.

---

## 3. Work Groups

### M3-A: LLM Grounding, Number Checker & Provider Switch
- **Goal:** Complete explain-only LLM stack (`google_ai_studio`, `groq`, `nvidia_nim`, `deepseek_flash`, `ollama`, `openai_compatible` for `"ocrax"`, `fake`, `template`) with evidence blocks, deterministic number verification, and retry-once -> `template` fallback.
- **Files:**
  - Modify: `src/modelmedic/llm/client.py`, `src/modelmedic/llm/__init__.py`, `src/modelmedic/data/settings_loader.py`, `.env.example`
  - Create: `src/modelmedic/llm/grounding.py`, `src/modelmedic/llm/number_checker.py`, `tests/test_llm_grounding.py`
- **Dependencies:** None (blocks `M3-B`, `M3-C`, `M3-G`).
- **Acceptance Tests (fast, hermetic, no network):** `fake` & `template` providers; `"ocrax"` `openai_compatible` config resolution from `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY`; number checker rejects invented floats/ints/percentages and accepts logged values (with tolerance); retry-once on mocked 429/5xx falls back to `template`; secret redaction check.
- **Definition of Done:** `ruff`, `pyrefly`, and `pytest -q tests/test_llm_grounding.py` pass with 0 live network calls.
- **Estimated Effort:** Small–Medium (1 session).
- **User Terminal Commands:** None required (optional live smoke via `scripts/llm_smoke.py` if user wants to test `"ocrax"` / Groq).

### M3-B: LangGraph 6-Agent Workflow & Topologies
- **Goal:** Implement `Inspector`, `Investigator`, `Strategist`, `Fixer`, `Verifier`, and `Chat Assistant` in LangGraph emitting real `RunEvent`s to `EventBus`, supporting `plain_loop`, `sequential_6`, and `parallel_critic`.
- **Files:**
  - Create: `src/modelmedic/agents/__init__.py`, `src/modelmedic/agents/state.py`, `src/modelmedic/agents/events.py`, `src/modelmedic/agents/nodes.py`, `src/modelmedic/agents/graph.py`, `tests/test_agents.py`
  - Modify: `src/modelmedic/pipeline/run_loop.py` (optional topology dispatch hook)
- **Dependencies:** `M3-A` (for `Chat Assistant` grounding/fallback).
- **Acceptance Tests (fast, hermetic):** All 3 topologies (`plain_loop`, `sequential_6`, `parallel_critic`) run on tiny synthetic data with `fake` LLM; `EventBus` receives ordered `seq_no` `RunEvent`s; `Verifier` node never calls LLM; critic veto skips VAULT read; static vault guard passes on `agents/`.
- **Definition of Done:** `ruff`, `pyrefly`, and `pytest -q tests/test_agents.py tests/test_splits_harden.py` pass.
- **Estimated Effort:** Medium (1–2 sessions).
- **User Terminal Commands:** None.

### M3-C: FastAPI Real Routes, Grounded Chat & SSE/Poll
- **Goal:** Replace all `501` stubs across `routes_runs.py`, `routes_chat.py`, `routes_analysis.py`, `routes_chooser.py`, `routes_registry.py` with real DB/EventBus-backed endpoints, add `ChatMessage` CRUD in `db/repository.py`, and support SSE + polling fallback.
- **Files:**
  - Modify: `src/modelmedic/api/routes_runs.py`, `src/modelmedic/api/routes_chat.py`, `src/modelmedic/api/routes_analysis.py`, `src/modelmedic/api/routes_chooser.py`, `src/modelmedic/api/routes_registry.py`, `src/modelmedic/db/repository.py`, `tests/test_api_sse.py`
  - Create: `tests/test_e2e_m3.py`
- **Dependencies:** `M3-A`, `M3-B`.
- **Acceptance Tests (fast, hermetic):** Every stub route returns real 200/201/4xx JSON on SQLite test DB (`fake` LLM for chat); `POST /api/runs/{id}/chat` persists verified `ChatMessage` and enforces `number_checker`; SSE `Last-Event-ID` replay + JSON polling endpoint match; `POST /api/runs/{id}/approve` records human approval; zero vault rows or secrets in responses.
- **Definition of Done:** `ruff`, `pyrefly`, `pytest -q tests/test_api_sse.py tests/test_e2e_m3.py`, and `pytest -q -m mysql` pass.
- **Estimated Effort:** Medium–Large (2 sessions).
- **User Terminal Commands:** `.\.venv\Scripts\pytest.exe -q -m mysql` (if verifying against local MySQL 8).

### M3-D: Frontend Dashboard (Minimal-Demo Cut Line -> Full 15 Views)
- **Goal:** Build React + Vite + TypeScript + Tailwind + Recharts app driven strictly by real backend SSE/polling events.
- **Cut Line (Phase 1 — Demo-Ready):**
  - **Files:** `frontend/package.json`, `frontend/vite.config.ts`, `frontend/src/api/client.ts`, `frontend/src/types/events.ts`, `frontend/src/components/{Layout,RealProgressBar,StatusBadge,ReplayBanner}.tsx`, `frontend/src/pages/{StartRun,LiveAgentSteps,Chat,Changes}.tsx`
  - **Dependencies:** `M3-C`.
  - **Acceptance Tests:** `npm run typecheck`, `npm run build`, and component/integration test asserting progress bars render only from real `RunEvent`s (`status === "running"`) and replay shows `"Replay of run #N"`.
- **Post-Cut Line (Phase 2 — Remaining 11 Views, only after Phase 1 passes):**
  - **Files:** `frontend/src/pages/{DetectorScores,DiagnosticsResults,GroupComparison,RepairAttempts,ChooserCompare,BenchmarkExplorer,ScalingCurves,RunHistory,Approvals,ModelRegistry,Settings}.tsx`
  - **Dependencies:** `M3-D` Phase 1.
- **Definition of Done:** Phase 1 builds & passes UI-event contract tests before starting Phase 2; Phase 2 builds cleanly with all 15 views wired to `M3-C` routes.
- **Estimated Effort:** Phase 1 Medium (1–2 sessions); Phase 2 Medium–Large (2 sessions).
- **User Terminal Commands:** `cd frontend; npm install; npm run build; npm run dev` (alongside `uvicorn modelmedic.api.main:app`).

### M3-E: Model-Family-Switch Repair
- **Goal:** Add a `REFITTABLE` repair that escalates from misspecified linear models (e.g., `logreg`) to tree/boosted models (`hist_gbm` / `lightgbm`) when `clean, misspecified` or cross-group trade-offs block linear fixes.
- **Files:**
  - Create: `src/modelmedic/repairs/model_switch_repairs.py`, `tests/test_model_switch_repair.py`
  - Modify: `src/modelmedic/repairs/registry.py`, `src/modelmedic/chooser/baselines.py` (optional routing update)
- **Dependencies:** None (parallelisable with `M3-D`).
- **Acceptance Tests (fast, hermetic):** Escalating `logreg` -> `hist_gbm` recovers nonlinear subgroup structure on VALIDATION without touching VAULT; respects `BLACK_BOX` mask (`SKIPPED`); never mutates original adapter.
- **Definition of Done:** `ruff`, `pyrefly`, and `pytest -q tests/test_model_switch_repair.py` pass.
- **Estimated Effort:** Small–Medium (1 session).
- **User Terminal Commands:** None.

### M3-F: Real Public Datasets & Group-Aware Splits
- **Goal:** Add cached loaders for real public datasets (UCI Adult, German Credit) and group-aware 4-way splits (`group_column`) so entity-linked rows never cross `train / val / VAULT / test`.
- **Files:**
  - Modify: `src/modelmedic/data/splits.py`, `src/modelmedic/data/settings_loader.py`, `tests/test_data_splits.py`
  - Create: `src/modelmedic/benchmark/datasets.py`, `tests/test_public_datasets.py`
- **Dependencies:** None (parallelisable with `M3-D` and `M3-E`).
- **Acceptance Tests (fast, hermetic, offline fixtures):** Group-aware split guarantees `0` shared `group_id` values across all 4 splits; determinism by seed; public dataset schema/metadata loader tested with tiny local CSV/Parquet fixtures (no live network in tests).
- **Definition of Done:** `ruff`, `pyrefly`, and `pytest -q tests/test_data_splits.py tests/test_public_datasets.py` pass.
- **Estimated Effort:** Small–Medium (1 session).
- **User Terminal Commands:** Download/cache real public datasets once locally if not bundled, then run any slow benchmark if desired.

### M3-G: Accept-Rate & Offline LLM-vs-Playbook Experiments (`Shiba-m3-accept`)
- **Goal:** On a **separate branch `Shiba-m3-accept`** cut from a freeze tag on `Shiba-m3`, evaluate accept-rate improvements on held-out seeds `101` and `202` (**Verifier unchanged**) and run an offline LLM-vs-playbook chooser comparison recorded in a new `D-M3-*` decision.
- **Files:**
  - Modify/Create on `Shiba-m3-accept` only: experiment scripts / `docs/DECISIONS.md` (`D-M3-*`) / `docs/reports/`
- **Dependencies:** `M3-A`, `M3-E`, `M3-F`, and a freeze tag on `Shiba-m3`.
- **Acceptance Tests:** Fast unit tests verify held-out seed isolation and `D-M3-*` schema; no Verifier threshold/CI/harm-mode changes.
- **Definition of Done:** User runs benchmark on seeds `101` and `202` and logs results; `D-M3-*` records honest win/tie/loss numbers.
- **Estimated Effort:** Small setup + user-run overnight benchmarks.
- **User Terminal Commands:**
  `.\.venv\Scripts\python.exe scripts\run_benchmark.py --size medium --seed 101 --out data\benchmarks`
  `.\.venv\Scripts\python.exe scripts\run_benchmark.py --size medium --seed 202 --out data\benchmarks`

---

## 4. Recommended Order of Work

```text
M3-A (LLM grounding/switch)
  └─▶ M3-B (LangGraph 6 agents)
        └─▶ M3-C (FastAPI real routes + SSE/poll + chat)
              └─▶ [DEMO CUT LINE] M3-D Phase 1 (Start Run, Live Agent Steps, Chat, Changes)
                    ├──▶ M3-D Phase 2 (Remaining 11 views)   [parallelisable]
                    ├──▶ M3-E (Model-family-switch repair)   [parallelisable]
                    └──▶ M3-F (Public datasets + group split)[parallelisable]
                          └─▶ Freeze tag ─▶ M3-G on Shiba-m3-accept (seeds 101/202 + LLM-vs-playbook)
```

- **Why this order:** `M3-A -> M3-B -> M3-C -> M3-D (Phase 1)` unlocks the end-to-end live demo earliest without blocking on 11 secondary UI pages or new benchmark datasets. Once the 4-view demo works, `M3-D Phase 2`, `M3-E`, and `M3-F` have zero mutual dependencies and can run in parallel. `M3-G` stays isolated on `Shiba-m3-accept` after a freeze tag so `Shiba-m3` remains clean and reproducible.

---

## 5. Open Decisions for User

| # | Decision | Recommended Default | Blocks |
|---|---|---|---|
| **OD-1** | **LLM boundary rule:** Keep LLM strictly `explain-only` across M3, or allow an offline `LLMOnlySlot` / hybrid chooser comparison? | Keep **explain-only** in all runtime/Verifier paths; allow offline LLM-vs-playbook comparison only in `M3-G` behind a dedicated `D-M3-*` decision. | `M3-A` (wording/guard), `M3-G` |
| **OD-2** | **`"ocrax"` provider config:** Hardcode a custom endpoint or configure via `openai_compatible` using `.env` (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`)? | Configure via **`openai_compatible`** using `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` in `.env` (zero hardcoded URLs or vendor lock-in). | `M3-A` |
| **OD-3** | **Frontend cut line:** Ship the 4-view demo (`Start Run`, `Live Agent Steps`, `Chat`, `Changes`) first, or build all 15 views before integration? | **4-view cut line first**, then remaining 11 views in Phase 2. | `M3-D` |
| **OD-4** | **Vendored `.agents/plugins/ponytail`:** Keep or delete from repo? | **Keep** for now (or remove in a dedicated cleanup commit later); `AGENTS.md` already carries the active rules, so deleting it later has zero code impact. | None (housekeeping) |

---

## 6. Risks & Mitigations

1. **Free LLM tier rate limits / outages (`429`/`5xx`):** Retry once with `SlidingWindowRateLimiter`, then fall back cleanly to deterministic `template`; use `fake` in all automated tests.
2. **Number-checker false rejections:** Normalize percentage vs decimal forms (e.g. `25.3%` <-> `0.253`), rounded display precision (`±1e-3`), and integer counts from the evidence block; log mismatches cleanly.
3. **SSE disconnects / proxy timeouts:** `EventBus` persists every event to MySQL `steps` with monotonic `seq_no` and supports `Last-Event-ID` replay plus JSON polling fallback in `frontend/src/api/client.ts`.
4. **Frontend scope creep:** Enforce the 4-view Demo Cut Line (`M3-D` Phase 1) before starting the remaining 11 views.
5. **Slow test suite bloat:** Keep all M3 unit/API/agent tests fast (`fake` LLM, tiny synthetic fixtures, SQLite in unit tests); mark any multi-seed/large benchmark test `@pytest.mark.slow`.
6. **Memory on 16 GB laptop:** Keep `n_jobs <= 2`, `memory_limit_mb` caps, Polars lazy/streaming scans, and avoid running multiple heavy model-fitting processes concurrently.

---

## 7. Ready-to-Paste Prompts (One per Group)

- **Prompt M3-A (`llm/`):**
  > Implement M3-A on `Shiba-m3` per `docs/M3_PLAN.md`, `AGENTS.md`, and `.agents/rules/llm-rules.md`. Update `src/modelmedic/llm/client.py` (add `ollama` and `openai_compatible` for `"ocrax"` via `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY`, plus `google_ai_studio`, `groq`, `nvidia_nim`, `deepseek_flash`, `fake`, `template`), `src/modelmedic/data/settings_loader.py`, and `.env.example`. Create `src/modelmedic/llm/grounding.py`, `src/modelmedic/llm/number_checker.py`, and `tests/test_llm_grounding.py` (using `fake`/`template` only, no network). Run `ruff`, `pyrefly`, and `pytest -q tests/test_llm_grounding.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-B (`agents/`):**
  > Implement M3-B on `Shiba-m3` per `docs/M3_PLAN.md` and `.agents/rules/project-context.md`. Create `src/modelmedic/agents/` (`state.py`, `events.py`, `nodes.py`, `graph.py`, `__init__.py`) implementing the 6 LangGraph agents (`Inspector`, `Investigator`, `Strategist`, `Fixer`, `Verifier`, `Chat Assistant`), emitting real `RunEvent`s to `EventBus`, supporting `plain_loop`, `sequential_6`, and `parallel_critic`. Keep Verifier/stop rules/vault strictly deterministic (no LLM). Add `tests/test_agents.py`, run `ruff`, `pyrefly`, and `pytest -q tests/test_agents.py tests/test_splits_harden.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-C (`api/` + `db/`):**
  > Implement M3-C on `Shiba-m3` per `docs/M3_PLAN.md`. Replace all `501` stubs in `src/modelmedic/api/routes_runs.py`, `routes_chat.py`, `routes_analysis.py`, `routes_chooser.py`, and `routes_registry.py` with real DB/EventBus-backed endpoints, add `ChatMessage` persistence in `src/modelmedic/db/repository.py`, and wire grounded chat through `M3-A` (`fake` LLM in tests). Update `tests/test_api_sse.py` and create `tests/test_e2e_m3.py`. Run `ruff`, `pyrefly`, and `pytest -q tests/test_api_sse.py tests/test_e2e_m3.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-D1 (`frontend/` Cut Line):**
  > Implement M3-D Phase 1 (Demo Cut Line) on `Shiba-m3` per `docs/M3_PLAN.md`. Scaffold `frontend/` (React + Vite + TypeScript + Tailwind + Recharts) with `src/api/client.ts` (REST + SSE with `Last-Event-ID` and polling fallback), `src/types/events.ts`, shared `RealProgressBar`/`ReplayBanner`, and the 4 cut-line views: `StartRun`, `LiveAgentSteps`, `Chat`, and `Changes`. Progress UI must render strictly from real backend `RunEvent`s. Run `npm run typecheck`, `npm run build`, and frontend tests, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-D2 (`frontend/` Remaining 11 Views):**
  > Implement M3-D Phase 2 on `Shiba-m3` per `docs/M3_PLAN.md`: add the remaining 11 views (`DetectorScores`, `DiagnosticsResults`, `GroupComparison`, `RepairAttempts`, `ChooserCompare`, `BenchmarkExplorer`, `ScalingCurves`, `RunHistory`, `Approvals`, `ModelRegistry`, `Settings`) wired to `M3-C` endpoints. Run `npm run typecheck` and `npm run build`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-E (`repairs/` Model-Family-Switch):**
  > Implement M3-E on `Shiba-m3` per `docs/M3_PLAN.md`: create `src/modelmedic/repairs/model_switch_repairs.py` and register it in `src/modelmedic/repairs/registry.py` (`REFITTABLE` only, never mutates original adapter, never reads VAULT). Add `tests/test_model_switch_repair.py`, run `ruff`, `pyrefly`, and `pytest -q tests/test_model_switch_repair.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-F (`data/` + `benchmark/` Public Datasets & Group-Aware Splits):**
  > Implement M3-F on `Shiba-m3` per `docs/M3_PLAN.md`: add deterministic group-aware 4-way split support (`group_column`) in `src/modelmedic/data/splits.py` and `settings_loader.py`, and add UCI Adult / German Credit loaders in `src/modelmedic/benchmark/datasets.py`. Add offline unit tests in `tests/test_data_splits.py` and `tests/test_public_datasets.py` (no live network). Run `ruff`, `pyrefly`, and those tests, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-G (`Shiba-m3-accept` Experiments Branch):**
  > Create a freeze tag on `Shiba-m3` and branch `Shiba-m3-accept`. Do NOT modify Verifier accept rules, thresholds, CI logic, or harm tolerance. Prepare the experiment runner/config for held-out seeds `101` and `202` and the offline LLM-vs-playbook comparison (with a new `D-M3-*` entry in `docs/DECISIONS.md`). Do NOT run long benchmarks yourself; print the exact PowerShell commands for the user to run, run fast tests + `ruff` + `pyrefly`, commit on `Shiba-m3-accept` without attribution lines, and end with what you did not check.
