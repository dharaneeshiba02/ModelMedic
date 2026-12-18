# ModelMedic (RECLAIM) — Progress Tracker

## Current Focus
- **2026-12-18 Frontend API contract & error fixes:** Fixed `frontend/src/types/events.ts`, `frontend/src/api/client.ts`, `App.tsx`, `StartRun.tsx`, `Changes.tsx`, and `Chat.tsx` to match real FastAPI schemas (`FindingSummary.confidence_interval` replacing phantom `confidence` `NaN`, removing phantom `display_status`/`approval`, attaching named `EventSource` listeners for `format_sse`, omitting `Content-Type` on `GET`, validating response shapes, and logging/displaying specific network/HTTP/shape errors); added `scripts/export_api_fixtures.py` and committed real `TestClient` JSON fixtures in `frontend/src/test/fixtures/` with compile-time and runtime contract tests.
- **2026-12-18 PR #2 review follow-up:** Verified two reviewer claims on `Shiba-m3`: replaced the uniform `"Sampling Rate"` (`0.200`) scaling table column in `benchmark/report.py` with stage-accurate `"Input Scope / Cap"` rendering (regenerating `docs/reports/M2_benchmark_report.md` without modifying `scaling_results.json`), and anchored fraction matching in `scripts/sync_calibration_artifacts.py` with a regression test.
- **2026-12-07 M2 audit follow-up:** Fixed pipeline cache input binding, made vault scenario callbacks feature-only, strengthened slow verifier calibration assertions, standardized integer-derived accept-rate rendering, documented row-based split limits, and escaped quoted DuckDB paths. Report regenerated from the existing benchmark Parquet; no benchmark or slow test run.
- **Milestone 1 Complete** (Groups A–F: `data/`, `adapters/`, `injectors/`, `baseline/trainer.py`, `db/`, `api/` skeleton + SSE).
- **Milestone 2 Complete** (Groups A–H):
  - Implemented deterministic detectors (`subgroup_detector.py`, `noise_detector.py`, `shift_detector.py`) and diagnostics (`error_diag.py`, `fairlearn_diag.py`, `shap_diag.py`, permutation importance) reading `TRAIN` and `VALIDATION` only.
  - Implemented whitelisted repairs (`subgroup_repairs.py`, `noise_repairs.py`, `shift_repairs.py`, `blackbox_repairs.py`) with isolated execution (`process`/`inproc` + timeout/budget) and deterministic `VAULT`-once Verifier + Critic + Stop Rules.
  - Implemented `SmartChooser` (LinUCB / Thompson Sampling), offline outcome grid & LODO/LOFO replay (`chooser/`), `run_repair_pipeline` (`pipeline/run_loop.py`), and powered `99`-scenario E2E benchmark + scaling harness + report exporter (`benchmark/`, `docs/reports/M2_benchmark_report.md`).
  - Added provider-agnostic OpenAI-compatible HTTP `llm/client.py` (`llm_enabled=False` by default; never used in Verifier/decisions), `README.md`, `scripts/demo_m2.py`, and `scripts/final_checks.ps1`.
- **Next:** Milestone 3 — LLM chooser arms & comparison vs playbook, multi-provider LLM grounding & number checker, LangGraph orchestration, FastAPI + React dashboard integration, model-family-switch repair, and labeled recent-data shift repair.

## Known Issues
- Borderline benchmark decisions can vary with `n_jobs`; the current report records the smart@0.01 scenario-23 flip and keeps `n_jobs` in the candidate fingerprint.

---

## Module Checklist (Build Order)

### 1. adapters/
- [x] `adapters/base.py` (`ModelAdapter` ABC with `black_box` and `refittable` levels)
- [x] `adapters/loader.py` (safe loader, pickle warning, library version mismatch check, external preprocessor)
- [x] `adapters/sklearn_adapter.py`
- [x] `adapters/xgboost_adapter.py` (sklearn API + native `.json`/`.ubj` + raw `Booster` wrapper)
- [x] `adapters/lightgbm_adapter.py` (sklearn API + native `.txt`)
- [x] `adapters/catboost_adapter.py` (sklearn API + native `.cbm`)

### 2. data/
- [x] `data/settings_loader.py` (target column, sensitive columns, task_type)
- [x] `data/io.py` (CSV/Parquet -> Parquet + DuckDB/Polars chunked reader)
- [x] `data/splits.py` (deterministic 4-way split `train / validation / VAULT / test` + VAULT guard)
- [x] `data/sampler.py` (stratified & chunked sampling for 10k–10M rows)

### 3. db/
- [x] `db/engine.py` (SQLAlchemy 2.x pooled engine: MySQL 8 required for runtime, SQLite for unit tests only)
- [x] `db/models.py` (10 ORM tables matching DDL)
- [x] `db/repository.py` (M1 CRUD + append-only `audit_log`; chooser/benchmark queries in M2)
- [x] Alembic `0001_initial_schema.py` migration

### 4. injectors/
- [x] `injectors/subgroup_drop.py`
- [x] `injectors/noisy_labels.py`
- [x] `injectors/data_shift.py`
- [ ] Stretch injectors (calibration, missing data, shortcut learning)

### 5. detectors/
- [x] `detectors/subgroup_detector.py` (chunked per-group metrics + numeric quantile binning + Bonferroni control)
- [x] `detectors/noise_detector.py` (out-of-fold disagreement / suspect row IDs + group concentration)
- [x] `detectors/shift_detector.py` (TRAIN vs VAL PSI/KS/chi-square + domain classifier AUC)
- [x] `detectors/scoring.py` (detector power, localization, and clean false-positive harness)

### 6. diagnostics/
- [x] `diagnostics/fairlearn_diag.py` (stratified sample + core fallback)
- [x] `diagnostics/shap_diag.py` (stratified sample, `n_jobs<=2`, permutation importance core)
- [x] `diagnostics/error_diag.py` (error slicing by group & confidence bins)

### 7. repairs/
- [x] `repairs/registry.py` (fixed, tested repair whitelist + capability filtering)
- [x] `repairs/subgroup_repairs.py` (`subgroup_reweight`, `group_balance`)
- [x] `repairs/noise_repairs.py` (`drop_suspect_labels`, `relabel_high_conf`, `downweight_noise`, `resample_subgroup`)
- [x] `repairs/shift_repairs.py` & `repairs/blackbox_repairs.py` (`importance_reweight`, `threshold_postprocess`)
- [x] `repairs/runner.py` (process/inproc isolation, timeout, attempt budget, MLflow/DB logging)

### 8. verifier/
- [x] `verifier/evaluator.py` (plain-code VAULT-once check, harm<=2pt, paired bootstrap CI)
- [x] `verifier/critic.py` (deterministic sanity/leakage/regression critic)
- [x] `verifier/stop_rules.py` (target met, plateau patience=3, attempt budget, hidden time cap)

### 9. chooser/
- [x] `chooser/reward.py` (`targeted_gain - harm_weight*harm - time_weight*norm_time`)
- [x] `chooser/bandit.py` (disjoint LinUCB / Linear Thompson Sampling + JSON versioning)
- [x] `chooser/baselines.py` (`random`, `try_everything`, `fixed_playbook`, `oracle`, `LLMOnlySlot`)
- [x] `chooser/offline_eval.py` & `chooser/grid.py` (Half-A/Half-B grid, LODO and LOFO evaluation)

### 10. llm/
- [x] `llm/client.py` (OpenAI-compatible NVIDIA/Groq HTTP client, off by default, rate limit + key redaction)
- [ ] `llm/grounding.py` (M3: evidence-block builder from MySQL logs)
- [ ] `llm/number_checker.py` (M3: deterministic regex/float verification against logs)

### 11. agents/
- [ ] `agents/state.py` & `agents/events.py` (DB + SSE event bus)
- [ ] `agents/nodes.py` (Inspector, Investigator, Strategist, Fixer, Verifier, Chat Assistant)
- [ ] `agents/graph.py` (`plain_loop`, `sequential_6`, `parallel_critic` topologies + MLflow logging)

### 12. benchmark/
- [x] `benchmark/datasets.py` (synthetic + OpenML/sklearn dataset loaders)
- [x] `benchmark/runner.py` (99-scenario powered E2E benchmark, resumable Parquet/JSONL, TEST reporting-only)
- [x] `benchmark/scaling.py` & `benchmark/report.py` (`psutil` RSS + log-log slope harness, Markdown/CSV/PNG exporter)

### 13. api/
- [x] `api/main.py` & `api/routes_runs.py` (`/health`, M1 501 stubs, real-event SSE stream with `Last-Event-ID`)
- [x] `api/routes_analysis.py` (M1 501 stubs)
- [x] `api/routes_chooser.py` (M1 501 stubs)
- [x] `api/routes_chat.py` & `api/routes_registry.py` (M1 501 stubs)

### 14. frontend/
- [ ] `frontend/src/api/client.ts` & `frontend/src/types/events.ts` (typed REST + SSE with polling fallback)
- [ ] Core views: Start Run, Live Agent Timeline (real events + `"Replay of run #N"`), Chat, Changes, Repair Attempts, Approvals
- [ ] Analysis & research views: Detector Scores, Diagnostics Results, Group Comparison, Chooser Compare, Benchmark Explorer, Scaling Curves, Run History, Model/Adapter Registry, Settings

### 15. tests/
- [ ] Unit tests (`adapters`, `data`, `db`, `injectors`, `detectors`, `diagnostics`, `repairs`, `verifier`, `chooser`, `llm`, `agents`)
- [ ] VAULT leakage test & adapter contract tests per model family
- [ ] Scaling tests, real-event UI mapping test (`test_api_sse.py`), and E2E test

### 16. evaluation & write-up
- [ ] Complete benchmark grid + LODO/LOFO + agent topology ablation
- [ ] Measured scaling curve (10k–10M rows) & honest failure reporting
- [ ] RECLAIM paper draft & ModelMedic demo rehearsal
