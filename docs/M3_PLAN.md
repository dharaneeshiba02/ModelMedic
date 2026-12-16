# ModelMedic / RECLAIM — Milestone 3 Implementation Plan

> **Branch:** `Shiba-m3` (includes M2 final `e9e44e8` via merge commit `00dd407`)  
> **Rule:** Planning document only. Follow `AGENTS.md`, `.agents/rules/llm-rules.md`, and `.agents/rules/project-context.md`.

---

## 1. Scope, Cut Line & Deliberate Cuts

### In Scope for Milestone 3
- **(a) LLM Layer (Explain-Only):** Complete `src/modelmedic/llm/` with a single provider switch (`google_ai_studio`, `groq`, `nvidia_nim`, `deepseek_flash`, `ollama`, `openai_compatible` for `"ocrax"`, `fake`, `template`), evidence-block grounding (`grounding.py`), deterministic numeric verification (`number_checker.py`), retry-once then `template` fallback, `D-M3-01` decision record, and updated provider lists in `AGENTS.md` and `.agents/rules/llm-rules.md`.
- **(b) LangGraph 6-Agent Workflow:** `src/modelmedic/agents/` (`Inspector`, `Investigator`, `Strategist`, `Fixer`, `Verifier`, `Chat Assistant`) emitting real `RunEvent`s to `EventBus` / `steps`, supporting `plain_loop`, `sequential_6`, and `parallel_critic`. `Strategist` only explains the chooser's choice and never selects or reranks repairs.
- **(c) Real FastAPI Routes:** Replace all `501` stubs in `src/modelmedic/api/routes_*.py` with DB-backed endpoints, SSE (`Last-Event-ID`) + polling fallback, and grounded `POST/GET /api/runs/{run_id}/chat`.
- **(d) Frontend (`frontend/`) with Minimal-Demo Cut Line:**
  - **M3-D1 (Cut Line — required):** `Start Run`, `Live Agent Steps`, `Chat`, `Changes` (plus typed REST/SSE+poll client and `"Replay of run #N"` banner).
  - **M3-D2 (Optional — last):** remaining 11 views of the 15 (`Detector Scores`, `Diagnostics Results`, `Group Comparison`, `Repair Attempts`, `Chooser Compare`, `Benchmark Explorer`, `Scaling Curves`, `Run History`, `Approvals`, `Model/Adapter Registry`, `Settings`).
- **(e) Model-Family-Switch Repair:** New repair in `src/modelmedic/repairs/` escalating from misspecified linear models (e.g., `logreg`) to tree/boosted families when `clean, misspecified` or cross-group trade-offs occur.
- **(f) Real Public Datasets & Group-Aware Splits:** Loaders for 2 public tabular datasets (UCI Adult, German Credit) and deterministic group-aware 4-way splits (`group_column`) in `data/splits.py`.
- **(g) Separate Experiments Branch (`Shiba-m3-accept`):** Implement accept-rate improvements (`fixed_playbook_v3` varying repair family per attempt, a net-positive-validation-reward gate before verification, and a larger-vault dataset stratum) using **seed 42 only**, then tag **`m3-freeze-1`**, then user runs **held-out seeds 101 and 202** once. **Verifier unchanged.**
- **(h) Demo Packaging & Prepared Run (`M3-H`):** One-command demo script, README run instructions, and a sample prepared run.

### Deliberate Cuts (M3 Scope Reductions)
- **Public datasets:** Reduced from 10–20 benchmark datasets to **2 public datasets** (UCI Adult, German Credit).
- **10M-row scaling:** Deferred beyond M3 (M2 measured 1k–100k rows; 1M optional).
- **Secondary frontend views (`M3-D2`):** Moved last and marked **optional** after `M3-D1` + `M3-E`/`M3-F`/`M3-G`/`M3-H`.

---

## 2. Hard Rules (Non-Negotiable)

1. **LLM Boundary:** The LLM is **explain-only** and **never** appears in `verifier/`, `data/splits.py` (vault), `chooser/`, stop rules, repair selection/reranking, or accept/reject decisions.
2. **Vault Isolation:** `SplitName.VAULT` is read **once per `run_id`** by `verify_repair` only, with `candidate_fingerprint` binding.
3. **Secrets Hygiene:** API keys, `DATABASE_URL`, and `MYSQL_TEST_URL` live only in `.env` on the backend; never in `frontend/`, logs, events, or Git.
4. **MySQL 8 Runtime:** MySQL 8 is required for all runtime paths (`api`, `agents`, `pipeline`, `scripts`); SQLite is strictly for isolated unit tests.
5. **Real Progress Only:** Every spinner/progress bar in `frontend/` must consume real backend `RunEvent`s from `steps` / `EventBus`; zero fake timers.
6. **Execution Discipline:** Agents run only fast hermetic unit/contract tests (`fake`/`template` LLM, no network). Long jobs (`-m slow`, benchmarks, scaling runs) are run by the user in his own terminal with log files under `logs/` or `data/benchmarks/`.

---

## 3. Work Groups (In Execution Order)

### Cleanup (Pre-`M3-A` or Separate Commit): Remove Vendored Ponytail Plugin (`OD-4`)
- Delete `.agents/plugins/ponytail/` in its own dedicated cleanup commit (zero code impact; `AGENTS.md` already holds the active rules).

### M3-A: LLM Grounding, Number Checker & Provider Switch
- **Goal:** Complete explain-only LLM stack (`google_ai_studio`, `groq`, `nvidia_nim`, `deepseek_flash`, `ollama`, `openai_compatible` for `"ocrax"` via `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY`, `fake`, `template`) with evidence blocks, deterministic number verification, retry-once -> `template` fallback, `D-M3-01` decision record, and updated provider lists in `AGENTS.md` and `.agents/rules/llm-rules.md`.
- **Files:**
  - Modify: `src/modelmedic/llm/client.py`, `src/modelmedic/llm/__init__.py`, `src/modelmedic/data/settings_loader.py`, `.env.example`, `docs/DECISIONS.md` (`D-M3-01`), `AGENTS.md`, `.agents/rules/llm-rules.md`
  - Create: `src/modelmedic/llm/grounding.py`, `src/modelmedic/llm/number_checker.py`, `tests/test_llm_grounding.py`
- **Dependencies:** None (blocks `M3-B`, `M3-C`, `M3-H`).
- **Acceptance Tests (fast, hermetic, no network):** `fake` & `template` providers; `"ocrax"` `openai_compatible` config resolution from `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY`; number checker rejects invented floats/ints/percentages and accepts logged values; retry-once on mocked 429/5xx falls back to `template`; secret redaction check; **static AST/import test confirming `modelmedic.llm` is not imported from `verifier/`, `data/splits.py` (vault), or `chooser/` modules**.
- **Definition of Done:** `ruff`, `pyrefly`, and `pytest -q tests/test_llm_grounding.py` pass with 0 live network calls, `D-M3-01` recorded, and provider lists synced.
- **Estimated Effort:** Small–Medium (1 session).
- **User Terminal Commands:** None required (optional `scripts/llm_smoke.py` for live provider check).

### M3-B: LangGraph 6-Agent Workflow & Topologies
- **Goal:** Implement `Inspector`, `Investigator`, `Strategist`, `Fixer`, `Verifier`, and `Chat Assistant` in LangGraph emitting real `RunEvent`s to `EventBus`, supporting `plain_loop`, `sequential_6`, and `parallel_critic` (where `Critic` and a validation-only non-target group harm + finite-prediction check run in parallel and join before `Verifier`). **`Strategist` only explains the chooser's choice and never selects or reranks repairs.**
- **Files:**
  - Create: `src/modelmedic/agents/__init__.py`, `src/modelmedic/agents/state.py`, `src/modelmedic/agents/events.py`, `src/modelmedic/agents/nodes.py`, `src/modelmedic/agents/graph.py`, `tests/test_agents.py`
  - Modify: `src/modelmedic/pipeline/run_loop.py` (optional topology dispatch hook)
- **Dependencies:** `M3-A`.
- **Acceptance Tests (fast, hermetic):** All 3 topologies (`plain_loop`, `sequential_6`, `parallel_critic`) run on tiny synthetic data with `fake` LLM; `EventBus` receives ordered `seq_no` `RunEvent`s; `Verifier` node never calls LLM; **`Strategist` node only produces an explanation and leaves the chooser's selected `ActionSpec` unchanged**; critic veto skips VAULT read; static vault guard passes on `agents/`.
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

### M3-D1: Frontend Minimal-Demo Cut Line (4 Views)
- **Goal:** Build React + Vite + TypeScript + Tailwind + Recharts app with the 4 core demo views driven strictly by real backend SSE/polling events.
- **Files:** `frontend/package.json`, `frontend/vite.config.ts`, `frontend/src/api/client.ts`, `frontend/src/types/events.ts`, `frontend/src/components/{Layout,RealProgressBar,StatusBadge,ReplayBanner}.tsx`, `frontend/src/pages/{StartRun,LiveAgentSteps,Chat,Changes}.tsx`
- **Dependencies:** `M3-C`.
- **Acceptance Tests:** `npm run typecheck`, `npm run build`, and component/integration test asserting progress bars render only from real `RunEvent`s (`status === "running"`) and replay shows `"Replay of run #N"`.
- **Definition of Done:** Cut-line app builds cleanly and integrates end-to-end with `M3-C` API.
- **Estimated Effort:** Medium (1–2 sessions).
- **User Terminal Commands:** `cd frontend; npm install; npm run build; npm run dev` (alongside `uvicorn modelmedic.api.main:app`).

### M3-E: Model-Family-Switch Repair
- **Goal:** Add a `REFITTABLE` repair that escalates from misspecified linear models (e.g., `logreg`) to tree/boosted models (`hist_gbm` / `lightgbm`) when `clean, misspecified` or cross-group trade-offs block linear fixes.
- **Files:**
  - Create: `src/modelmedic/repairs/model_switch_repairs.py`, `tests/test_model_switch_repair.py`
  - Modify: `src/modelmedic/repairs/registry.py`, `src/modelmedic/chooser/baselines.py` (optional routing update)
- **Dependencies:** None (parallelisable with `M3-F` after `M3-D1`).
- **Acceptance Tests (fast, hermetic):** Escalating `logreg` -> `hist_gbm` recovers nonlinear subgroup structure on VALIDATION without touching VAULT; respects `BLACK_BOX` mask (`SKIPPED`); never mutates original adapter.
- **Definition of Done:** `ruff`, `pyrefly`, and `pytest -q tests/test_model_switch_repair.py` pass.
- **Estimated Effort:** Small–Medium (1 session).
- **User Terminal Commands:** None.

### M3-F: Real Public Datasets & Group-Aware Splits
- **Goal:** Add cached loaders for 2 real public datasets (UCI Adult, German Credit) and deterministic group-aware 4-way splits (`group_column`) so entity-linked rows never cross `train / val / VAULT / test`.
- **Files:**
  - Modify: `src/modelmedic/data/splits.py`, `src/modelmedic/data/settings_loader.py`, `tests/test_data_splits.py`
  - Create: `src/modelmedic/benchmark/datasets.py`, `tests/test_public_datasets.py`
- **Dependencies:** None (parallelisable with `M3-E`).
- **Acceptance Tests (fast, hermetic, offline fixtures):** Group-aware split guarantees `0` shared `group_id` values across all 4 splits; determinism by seed; UCI Adult & German Credit schema/metadata loader tested with tiny local CSV/Parquet fixtures (no live network in tests).
- **Definition of Done:** `ruff`, `pyrefly`, and `pytest -q tests/test_data_splits.py tests/test_public_datasets.py` pass.
- **Estimated Effort:** Small–Medium (1 session).
- **User Terminal Commands:** Cache public datasets locally once if running slow benchmarks.

### M3-G: Accept-Rate Improvements (`Shiba-m3-accept`)
- **Goal:** On a **separate branch `Shiba-m3-accept`**, implement accept-rate improvements (**Verifier unchanged**):
  1. `fixed_playbook_v3` varying repair family per attempt;
  2. A net-positive-validation-reward gate before verification;
  3. A larger-vault dataset stratum.
  Develop and tune strictly on **seed 42 only**, then create tag **`m3-freeze-1`**, then the user runs **held-out seeds 101 and 202** once (plus optional offline LLM-vs-playbook comparison under a separate `D-M3-*` decision).
- **Files:**
  - Modify/Create on `Shiba-m3-accept` only: `src/modelmedic/chooser/baselines.py`, `src/modelmedic/pipeline/run_loop.py`, `src/modelmedic/benchmark/runner.py`, `docs/DECISIONS.md` (`D-M3-*`), unit tests
- **Dependencies:** `M3-E`, `M3-F`.
- **Acceptance Tests (fast, hermetic):** Unit tests for `fixed_playbook_v3`, net-positive-validation-reward gate (skips VAULT read when validation reward `<= 0`), larger-vault stratum selection, and zero changes to `verifier/` accept rules/CI/harm tolerance.
- **Definition of Done:** Seed-42 unit checks pass -> `m3-freeze-1` tag created -> user executes held-out seeds `101` & `202` once and logs results.
- **Estimated Effort:** Medium (1–2 sessions) + user-run held-out benchmarks.
- **User Terminal Commands (after `m3-freeze-1` tag):**
  `.\.venv\Scripts\python.exe scripts\run_benchmark.py --size medium --seed 101 --out data\benchmarks | Tee-Object -FilePath logs\bench_s101.log`
  `.\.venv\Scripts\python.exe scripts\run_benchmark.py --size medium --seed 202 --out data\benchmarks | Tee-Object -FilePath logs\bench_s202.log`

### M3-H: One-Command Demo Script, README Run Instructions & Sample Prepared Run
- **Goal:** Package a smooth one-command demo flow (`scripts/demo_m3.py`), update `README.md` with M3 startup/demo instructions, and include a reproducible sample prepared run (artifact/scripted fixture, no secrets or `.pkl` blobs in Git).
- **Files:**
  - Create: `scripts/demo_m3.py`, `tests/test_demo_m3.py` (fast smoke test using `fake` LLM + SQLite/temp dir)
  - Modify: `README.md`
- **Dependencies:** `M3-C`, `M3-D1`.
- **Acceptance Tests (fast, hermetic):** `scripts/demo_m3.py --help` and dry/smoke execution against SQLite + `fake` LLM complete cleanly and produce a prepared run summary.
- **Definition of Done:** `ruff`, `pyrefly`, `pytest -q tests/test_demo_m3.py`, and documented one-command launch work cleanly.
- **Estimated Effort:** Small (1 session).
- **User Terminal Commands:** `.\.venv\Scripts\python.exe scripts\demo_m3.py`

### M3-D2 (Optional — Last): Remaining 11 Frontend Views
- **Goal:** Complete the remaining 11 views (`DetectorScores`, `DiagnosticsResults`, `GroupComparison`, `RepairAttempts`, `ChooserCompare`, `BenchmarkExplorer`, `ScalingCurves`, `RunHistory`, `Approvals`, `ModelRegistry`, `Settings`) wired to `M3-C` endpoints.
- **Files:** `frontend/src/pages/*.tsx` (11 pages)
- **Dependencies:** `M3-D1` (and `M3-C`).
- **Acceptance Tests:** `npm run typecheck`, `npm run build`, and route-wiring smoke checks.
- **Definition of Done:** All 15 views build and render real API data without fake timers.
- **Estimated Effort:** Medium–Large (2 sessions).
- **User Terminal Commands:** `cd frontend; npm run build`

---

## 4. Recommended Order of Work

```text
[Cleanup: delete .agents/plugins/ponytail]
  └─▶ M3-A (LLM grounding/switch + static boundary test + D-M3-01)
        └─▶ M3-B (LangGraph 6 agents; Strategist explain-only)
              └─▶ M3-C (FastAPI real routes + SSE/poll + chat)
                    └─▶ [DEMO CUT LINE] M3-D1 (4 core UI views)
                          ├──▶ M3-E (Model-family-switch)        [parallelisable]
                          ├──▶ M3-F (2 public datasets + splits) [parallelisable]
                          └──▶ M3-H (One-command demo + README)  [after D1]
                                └─▶ M3-G on Shiba-m3-accept (seed 42 -> tag m3-freeze-1 -> user runs 101/202)
                                      └─▶ M3-D2 (Optional: remaining 11 UI views)
```

- **Why this order:** `M3-A -> M3-B -> M3-C -> M3-D1` gets the working end-to-end demo online fastest (`StartRun`, `LiveAgentSteps`, `Chat`, `Changes`). `M3-E` and `M3-F` are independent ML/data tasks that can run in parallel before `M3-G` branches `Shiba-m3-accept` for seed-42 improvements -> `m3-freeze-1` -> user's `101`/`202` runs. `M3-H` packages the demo, and `M3-D2` is optional last so secondary UI pages never block M3 delivery.

---

## 5. Decisions (All Resolved)

| # | Decision | Resolution | Status |
|---|---|---|---|
| **OD-1** | **LLM boundary rule** | **Decided: `explain-only`.** LLM never appears in `verifier/`, `data/splits.py` (vault), `chooser/`, stop rules, repair selection/reranking, or accept/reject. | Decided |
| **OD-2** | **`"ocrax"` provider config** | **Decided: `openai_compatible` via `.env`.** Configured with `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` (no hardcoded URLs). | Decided |
| **OD-3** | **Frontend cut line** | **Decided: 4-view cut line first (`M3-D1`),** remaining 11 views optional last (`M3-D2`). | Decided |
| **OD-4** | **Vendored `.agents/plugins/ponytail`** | **Decided: delete** in a separate cleanup commit. | Decided |

---

## 6. Risks & Mitigations

1. **Free LLM tier rate limits / outages (`429`/`5xx`):** Retry once with `SlidingWindowRateLimiter`, then fall back cleanly to deterministic `template`; use `fake` in all automated tests.
2. **Number-checker false rejections:** Normalize percentage vs decimal forms (`25.3%` <-> `0.253`), rounded display precision (`±1e-3`), and integer counts from the evidence block; log mismatches cleanly.
3. **SSE disconnects / proxy timeouts:** `EventBus` persists every event to MySQL `steps` with monotonic `seq_no` and supports `Last-Event-ID` replay plus JSON polling fallback in `frontend/src/api/client.ts`.
4. **Frontend scope creep:** Enforce `M3-D1` (4 views) and keep `M3-D2` (remaining 11 views) optional and last.
5. **Slow test suite bloat:** Keep all M3 unit/API/agent tests fast (`fake` LLM, tiny synthetic fixtures, SQLite in unit tests); mark any multi-seed/large test `@pytest.mark.slow`.
6. **Memory on 16 GB laptop:** Keep `n_jobs <= 2`, `memory_limit_mb` caps, Polars lazy/streaming scans, and avoid concurrent heavy model-fitting processes.

---

## 7. Ready-to-Paste Prompts (In Order)

- **Prompt M3-A (`llm/`):**
  > Implement M3-A on `Shiba-m3` per `docs/M3_PLAN.md`, `AGENTS.md`, and `.agents/rules/llm-rules.md`. Update `src/modelmedic/llm/client.py` (add `ollama` and `openai_compatible` for `"ocrax"` via `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY`, plus `google_ai_studio`, `groq`, `nvidia_nim`, `deepseek_flash`, `fake`, `template`), `src/modelmedic/data/settings_loader.py`, `.env.example`, `AGENTS.md`, and `.agents/rules/llm-rules.md`. Record `D-M3-01` in `docs/DECISIONS.md`. Create `src/modelmedic/llm/grounding.py`, `src/modelmedic/llm/number_checker.py`, and `tests/test_llm_grounding.py` (using `fake`/`template` only, no network, plus a static import test confirming `modelmedic.llm` is not imported from `verifier/`, `data/splits.py`, or `chooser/`). Run `ruff`, `pyrefly`, and `pytest -q tests/test_llm_grounding.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-B (`agents/`):**
  > Implement M3-B on `Shiba-m3` per `docs/M3_PLAN.md` and `.agents/rules/project-context.md`. Create `src/modelmedic/agents/` (`state.py`, `events.py`, `nodes.py`, `graph.py`, `__init__.py`) implementing the 6 LangGraph agents (`Inspector`, `Investigator`, `Strategist`, `Fixer`, `Verifier`, `Chat Assistant`), emitting real `RunEvent`s to `EventBus`, supporting `plain_loop`, `sequential_6`, and `parallel_critic`. `Strategist` must only explain the chooser's choice and never select or rerank repairs; `Verifier`/stop rules/vault stay deterministic with zero LLM calls. Add `tests/test_agents.py` (including a test proving `Strategist` leaves the chooser's `ActionSpec` unchanged), run `ruff`, `pyrefly`, and `pytest -q tests/test_agents.py tests/test_splits_harden.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-C (`api/` + `db/`):**
  > Implement M3-C on `Shiba-m3` per `docs/M3_PLAN.md`. Replace all `501` stubs in `src/modelmedic/api/routes_runs.py`, `routes_chat.py`, `routes_analysis.py`, `routes_chooser.py`, and `routes_registry.py` with real DB/EventBus-backed endpoints, add `ChatMessage` persistence in `src/modelmedic/db/repository.py`, and wire grounded chat through `M3-A` (`fake` LLM in tests). Update `tests/test_api_sse.py` and create `tests/test_e2e_m3.py`. Run `ruff`, `pyrefly`, and `pytest -q tests/test_api_sse.py tests/test_e2e_m3.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-D1 (`frontend/` Cut Line):**
  > Implement M3-D1 (Demo Cut Line) on `Shiba-m3` per `docs/M3_PLAN.md`. Scaffold `frontend/` (React + Vite + TypeScript + Tailwind + Recharts) with `src/api/client.ts` (REST + SSE with `Last-Event-ID` and polling fallback), `src/types/events.ts`, shared `RealProgressBar`/`ReplayBanner`, and the 4 cut-line views: `StartRun`, `LiveAgentSteps`, `Chat`, and `Changes`. Progress UI must render strictly from real backend `RunEvent`s. Run `npm run typecheck`, `npm run build`, and frontend tests, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-E (`repairs/` Model-Family-Switch):**
  > Implement M3-E on `Shiba-m3` per `docs/M3_PLAN.md`: create `src/modelmedic/repairs/model_switch_repairs.py` and register it in `src/modelmedic/repairs/registry.py` (`REFITTABLE` only, never mutates original adapter, never reads VAULT). Add `tests/test_model_switch_repair.py`, run `ruff`, `pyrefly`, and `pytest -q tests/test_model_switch_repair.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-F (`data/` + `benchmark/` Public Datasets & Group-Aware Splits):**
  > Implement M3-F on `Shiba-m3` per `docs/M3_PLAN.md`: add deterministic group-aware 4-way split support (`group_column`) in `src/modelmedic/data/splits.py` and `settings_loader.py`, and add UCI Adult & German Credit loaders in `src/modelmedic/benchmark/datasets.py`. Add offline unit tests in `tests/test_data_splits.py` and `tests/test_public_datasets.py` (no live network). Run `ruff`, `pyrefly`, and those tests, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-G (`Shiba-m3-accept` Accept-Rate Improvements):**
  > Branch `Shiba-m3-accept` from `Shiba-m3`. Do NOT modify Verifier accept rules, thresholds, CI logic, or harm tolerance. Implement `fixed_playbook_v3` (varying repair family per attempt), a net-positive-validation-reward gate before verification, and a larger-vault dataset stratum using **seed 42 only**. Add fast unit tests, run `ruff`, `pyrefly`, and fast `pytest -q`, commit without attribution lines, create tag `m3-freeze-1`, and print the exact PowerShell commands for the user to run held-out seeds `101` and `202` once; end with what you did not check.

- **Prompt M3-H (`scripts/demo_m3.py` & Sample Prepared Run):**
  > Implement M3-H on `Shiba-m3` per `docs/M3_PLAN.md`: create `scripts/demo_m3.py` (one-command demo + sample prepared run, no secrets or `.pkl` blobs in Git), update `README.md` with M3 run instructions, and add `tests/test_demo_m3.py` (fast, `fake` LLM, SQLite/temp dir). Run `ruff`, `pyrefly`, and `pytest -q tests/test_demo_m3.py`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.

- **Prompt M3-D2 (Optional — Remaining 11 Views):**
  > Implement optional M3-D2 on `Shiba-m3` per `docs/M3_PLAN.md`: add the remaining 11 views (`DetectorScores`, `DiagnosticsResults`, `GroupComparison`, `RepairAttempts`, `ChooserCompare`, `BenchmarkExplorer`, `ScalingCurves`, `RunHistory`, `Approvals`, `ModelRegistry`, `Settings`) wired to `M3-C` endpoints. Run `npm run typecheck` and `npm run build`, update `docs/M3_TRACKER.md`, commit without attribution lines, and end with what you did not check.
