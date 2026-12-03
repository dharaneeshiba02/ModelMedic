# Milestone 2 Tracker
Last updated: 2026-12-03 11:39 IST
Current status: Step 0 — planning complete, waiting for user "go" before writing Milestone 2 code.
Branch: Shiba-m2
Last commit: a9f21a0 Record passing Milestone 1 pre-merge checks in M1_TRACKER.md

---

## To-do list

### Group A — Contracts & Shared Types (src/modelmedic/types.py)
- [ ] A1. `types.py` (plus `settings_loader.py` & `.env.example` prefixes: `detector_`, `repair_`, `verifier_`, `chooser_`, `stop_`) — `Finding`, `Diagnosis`, `RepairAction`, `RepairResult`, `VerificationResult`, and Chooser input/output types; validation tests

### Group B — Detectors & Diagnostics (src/modelmedic/detectors/, diagnostics/)
- [ ] B1. `detectors/subgroup_detector.py` — per-group accuracy/macro-F1/recall on VALIDATION vs overall, min-rows & confidence-interval check, multiple-comparison control -> `Finding`
- [ ] B2. `detectors/noise_detector.py` — out-of-fold predicted probabilities on TRAIN, confident-disagreement suspect row IDs (TRAIN only), noise rate overall/per-class -> `Finding`
- [ ] B3. `detectors/shift_detector.py` — TRAIN vs VALIDATION PSI/KS (numeric), PSI/chi-square (categorical), classifier two-sample AUC -> `Finding`
- [ ] B4. `diagnostics/` (`fairlearn_diag.py`, `shap_diag.py`, `evidently_diag.py` or error-pattern diagnostics) — feature importance (SHAP / permutation fallback), per-group metrics, error patterns -> `Diagnosis`
- [ ] B5. `detectors/scoring.py` (or benchmark detector scorer) + `tests/test_detectors.py` & `tests/test_diagnostics.py` — score detectors over injected scenarios/seeds (detection rate, false alarm rate, localization, magnitude error, runtime vs rows)

### Group C — Repairs (src/modelmedic/repairs/)
- [ ] C1. `repairs/base.py` & `repairs/registry.py` — repair interface (name, target failures, required `AdapterLevel`, params, `apply() -> RepairResult`) and capability-filtering registry
- [ ] C2. `repairs/subgroup_repairs.py` — reweighting (inverse group frequency / multiplier levels) and group balancing for sklearn Pipelines, XGBoost, LightGBM, CatBoost
- [ ] C3. `repairs/noise_repairs.py` — label cleaning & resampling using B2 suspect IDs (drop capped by setting, high-confidence relabel, down-weight, oversample/undersample) on TRAIN only
- [ ] C4. `repairs/shift_repairs.py` & `repairs/blackbox_repairs.py` — importance-weighted retrain (TRAIN vs VALIDATION features only, never labels/vault) and black-box post-processing threshold wrapper
- [ ] C5. `repairs/runner.py` (scoring, wall-clock cost, safe failure catching + `steps` logging) & `tests/test_repairs.py`

### Group D — Verifier & Stop Rules (src/modelmedic/verifier/)
- [ ] A2. `verifier/evaluator.py` — plain-code VAULT evaluator (`VaultAccess` single read per `run_id`, targeted gain >= margin, harm elsewhere <= tolerance, bootstrap CI > 0, all thresholds recorded)
- [ ] A3. `verifier/stop_rules.py` (+ `critic.py` & `approvals` recording) — target reached, plateau over last 2–3 repairs, hidden time cap, "no safe repair found, original model kept" outcome, and `tests/test_verifier.py`

### Group E — Smart Chooser (src/modelmedic/chooser/)
- [ ] D1. `chooser/context.py` — build context vector (failure one-hot, severity, group size, family, adapter level, log rows, n_features, imbalance, time used, tried repairs) & mask invalid arms
- [ ] D2. `chooser/bandit.py` & `chooser/reward.py` — LinUCB / Thompson Sampling, fixed-playbook cold start, `chooser_versions` DB persistence, clipped VALIDATION reward
- [ ] D3. `chooser/offline_eval.py` — cached grid builder (resumable), bandit replay (only chosen reward revealed), LODO and LOFO generalization evaluation, regret vs oracle
- [ ] D4. `chooser/baselines.py` — `random`, `try_everything`, `fixed_playbook`, `oracle`, plus `llm_only` slot, and `tests/test_chooser.py`

### Group F — Integration (src/modelmedic/pipeline/run_loop.py)
- [ ] A4. `pipeline/run_loop.py` — end-to-end loop: scenario -> baseline -> detectors -> diagnostics -> chooser -> repair -> stop rules -> Verifier -> approval -> DB + real EventBus; E2E tests S1–S6 + contract tests

### Group G — Benchmark & Results (src/modelmedic/benchmark/)
- [ ] D5. `benchmark/runner.py`, `benchmark/scaling.py`, `benchmark/report.py` — full benchmark harness (means + CIs, `benchmark_results` DB + CSV/Parquet + Markdown summary, LODO/LOFO, detector B5 scores, honest losses, scaling curve)

### Group H — README & Final Checks
- [ ] H1. `README.md` & `scripts/demo_m2.py` — plain-English README (honest claims, status table, Mermaid+ASCII diagram, 4-way split/vault, models/limits, quick start, demo, structure, config, limitations, team credits)
- [ ] H2. Final M2 checks — verify all README commands, full `pytest -q` (incl. slow), `ruff check .`, `pyrefly check src tests`, clean-clone test in `ModelMedic-test`, `git grep -f` secret scan, `graphify update .`, update `docs/PROGRESS.md` & `docs/DECISIONS.md`

---

## Task log (newest first)

_No Milestone 2 tasks completed yet._

---

## Failures and blockers

_None yet._

---

## Decisions and deviations

- **D-M4-01** (2026-12-03): Added optional Milestone 4 (image-model support via embeddings) to `docs/PLAN.md`, gated until the tabular pipeline, benchmarks, dashboard/chatbot, and report draft are complete.

---

## How to resume

**Next task:** Group A (`A1` — `types.py` contracts & `settings_loader.py` M2 prefixes).
**Waiting for:** User to say "go" after reviewing the Milestone 2 checklist.
**Command to run first after resuming:** `.venv\Scripts\python.exe -m pytest -q -m "not slow"`
**Key context:** Milestone 1 is verified on `Shiba-m2` (`93 passed, 1 skipped`). **Reminder:** run `graphify update .` after finishing each group.
