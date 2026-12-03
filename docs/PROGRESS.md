# ModelMedic (RECLAIM) — Progress Tracker

## Current Focus
- **Milestone 1 Complete** (Groups A–F: `data/`, `adapters/`, `injectors/`, `baseline/trainer.py`, `db/`, `api/` skeleton + SSE; 93 tests passing incl. 1M-row slow tests).
- Next: Milestone 2 — `detectors/` (`subgroup_detector.py`, `noise_detector.py`, `shift_detector.py`).

## Known Issues
- None yet.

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
- [ ] `detectors/subgroup_detector.py` (chunked per-group metrics)
- [ ] `detectors/noise_detector.py` (out-of-fold disagreement / loss outliers)
- [ ] `detectors/shift_detector.py` (chunked PSI / KS)
- [ ] `build_problem_signature` normalizer

### 6. diagnostics/
- [ ] `diagnostics/fairlearn_diag.py` (stratified sample)
- [ ] `diagnostics/shap_diag.py` (stratified sample, `n_jobs<=2`)
- [ ] `diagnostics/evidently_diag.py` (stratified sample)

### 7. repairs/
- [ ] `repairs/registry.py` (fixed, tested repair whitelist)
- [ ] `repairs/subgroup_repairs.py` (`subgroup_reweight`, `subgroup_oversample`, `group_threshold_tune`)
- [ ] `repairs/noise_repairs.py` (`drop_suspicious_labels`, `soft_label_retrain`, `robust_sample_weight`)
- [ ] `repairs/shift_repairs.py` (`importance_reweight`, `retrain_recent_slice`, `drop_unstable_features`)

### 8. verifier/
- [ ] `verifier/evaluator.py` (plain-code VAULT check, harm<=2pt, multi-seed, rollback)
- [ ] `verifier/critic.py` (deterministic sanity/leakage/regression critic)
- [ ] `verifier/stop_rules.py` (target met, plateau 2-3 steps, hidden time cap)

### 9. chooser/
- [ ] `chooser/reward.py` (`problem_gain - harm_elsewhere - time_cost`)
- [ ] `chooser/bandit.py` (LinUCB / Thompson Sampling continuous learning from MySQL case log)
- [ ] `chooser/baselines.py` (`random`, `try_everything`, `fixed_playbook`, `llm_only`)
- [ ] `chooser/offline_eval.py` (LODO and LOFO generalization evaluation)

### 10. llm/
- [ ] `llm/client.py` (single provider switch incl. optional `ollama`, `fake`, `template` + retry-once fallback)
- [ ] `llm/grounding.py` (evidence-block builder from MySQL logs)
- [ ] `llm/number_checker.py` (deterministic regex/float verification against logs)

### 11. agents/
- [ ] `agents/state.py` & `agents/events.py` (DB + SSE event bus)
- [ ] `agents/nodes.py` (Inspector, Investigator, Strategist, Fixer, Verifier, Chat Assistant)
- [ ] `agents/graph.py` (`plain_loop`, `sequential_6`, `parallel_critic` topologies + MLflow logging)

### 12. benchmark/
- [ ] `benchmark/datasets.py` (10–20 OpenML/UCI/sklearn datasets + row caps)
- [ ] `benchmark/runner.py` (resumable chunks, batched MySQL writes after every scenario)
- [ ] `benchmark/scaling.py` (measured runtime & peak RSS curve 10k–10M rows)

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
