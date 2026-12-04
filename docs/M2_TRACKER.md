# Milestone 2 Tracker
Last updated: 2026-12-04 11:22 IST
Current status: Completed Group C3 (noise & label repairs in src/modelmedic/repairs/noise_repairs.py + empirical measurements). Ready for review before C4.
Branch: Shiba-m2
Last commit: a46957b Add C2b subgroup_underrepresented injector and fair repair benchmark

---

## To-do list

### Group A — Contracts & Shared Types (src/modelmedic/types.py)
- [x] A1. `types.py` (plus `settings_loader.py` & `.env.example` prefixes: `detector_`, `repair_`, `verifier_`, `chooser_`, `stop_`) — `Finding`, `Diagnosis`, `RepairAction`, `RepairResult`, `VerificationResult`, and Chooser input/output types; validation tests

### Group B — Detectors & Diagnostics (src/modelmedic/detectors/, diagnostics/)
- [x] B1. `detectors/subgroup_detector.py` — per-group accuracy/macro-F1/recall on VALIDATION vs overall, min-rows & confidence-interval check, multiple-comparison control -> `Finding`
- [x] B1b. `detectors/subgroup_detector.py` — quantile binning of numeric sensitive columns (`detector_subgroup_n_bins`), optional pairwise mode (`detector_subgroup_pairwise`), keep lowest-accuracy groups up to `detector_max_groups`, report tested & dropped counts with Bonferroni control
- [x] B2. `detectors/noise_detector.py` — out-of-fold predicted probabilities on TRAIN, confident-disagreement suspect row IDs (TRAIN only), noise rate overall/per-class -> `Finding`
- [x] B3. `detectors/shift_detector.py` — TRAIN vs VALIDATION PSI/KS (numeric), PSI/chi-square (categorical), classifier two-sample AUC -> `Finding`
- [x] B4. `diagnostics/` (`fairlearn_diag.py`, `shap_diag.py`, `error_diag.py`) — feature importance (`permutation_importance` core + lazy optional `shap`/`fairlearn` fallback), per-group metrics, error patterns -> `Diagnosis`
- [x] B5. `detectors/scoring.py` + `tests/test_detectors.py` & `tests/test_diagnostics.py` — score detectors over injected scenarios/seeds (detection rate, false alarm rate, localization, magnitude error, runtime vs rows)
- [x] M2-LLM. `llm/client.py` & `scripts/llm_smoke.py` — provider-agnostic OpenAI-compatible HTTP client (NVIDIA primary + Groq fallback, off by default, retries/backoff, sliding-window rate limiter, key redaction, static vault guard)

### Group C — Repairs (src/modelmedic/repairs/)
- [x] C1. `repairs/base.py` & `repairs/registry.py` — repair interface (name, target failures, required `AdapterLevel`, params, `apply() -> RepairResult`) and capability-filtering registry
- [x] C2. `repairs/subgroup_repairs.py` — reweighting (inverse group frequency / multiplier levels) and group balancing for sklearn Pipelines, XGBoost, LightGBM, CatBoost
- [x] C3. `repairs/noise_repairs.py` — label cleaning & resampling using B2 suspect IDs (drop capped by setting, high-confidence relabel, down-weight, oversample/undersample) on TRAIN only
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

## Known Findings (Feeds Smart Chooser & Pipeline)

- **C2b — Subgroup Repairs by Root Cause (measured without modifying repair logic):**
  - **Underrepresented subgroup (`subgroup_underrepresented`, `n=56/60` materialized scenarios with realized VALIDATION gap `> 0.05` across `logreg`, `random_forest`, `hist_gbm`, `xgboost`, `lightgbm` and 3 datasets):** Subgroup repairs work strongly on clean underrepresented groups.
    - `subgroup_reweight` (`multiplier=2.0`): improved `49/56` (`87.5%` [`78.6%`, `94.6%`]), mean target `+0.1200` [`+0.0898`, `+0.1534`], median `+0.1067` [`+0.0685`, `+0.1346`], mean overall `-0.0037` [`-0.0230`, `+0.0154`], mean other-groups `-0.1173` [`-0.1525`, `-0.0856`]. Highest target recovery, but aggressive upweighting harms majority groups.
    - `group_balance(oversample)`: improved `44/56` (`78.6%` [`67.9%`, `89.3%`]), mean target `+0.0957` [`+0.0648`, `+0.1270`], median `+0.0838` [`+0.0565`, `+0.1208`], mean overall `+0.0126` [`-0.0047`, `+0.0289`], mean other-groups `-0.0602` [`-0.0860`, `-0.0393`]. Best overall accuracy trade-off (`+0.0126` overall, lowest non-target harm).
    - `group_balance(undersample)`: improved `45/56` (`80.4%` [`69.6%`, `89.3%`]), mean target `+0.0763` [`+0.0493`, `+0.1056`], median `+0.0707` [`+0.0484`, `+0.0864`], mean overall `-0.0747` [`-0.0957`, `-0.0538`], mean other-groups `-0.2051` [`-0.2314`, `-0.1802`]. Unacceptably degrades other groups by discarding training rows.
  - **Label-corrupted subgroup (`subgroup_drop` / `label_flip`, `n=60/60` materialized scenarios with gap `> 0.05`):** Subgroup reweighting and balancing do **not** fix label corruption (`95%` bootstrap CIs on target accuracy gain all cross `0`): `subgroup_reweight` (`32/60 = 53.3%`, mean `+0.0063`, median `+0.0081`, overall `-0.0096`, other `-0.0209`); `group_balance(oversample)` (`16/60 = 26.7%`, mean `+0.0021`, median `+0.0000`, overall `-0.0026`, other `-0.0054`); `group_balance(undersample)` (`13/60 = 21.7%`, mean `+0.0028`, median `+0.0000`, overall `-0.0039`, other `-0.0077`).
  - **Chooser implication:** Route clean underrepresentation (`noise_detector` low/unconcentrated) to `group_balance(oversample)` / `subgroup_reweight`; route label-corrupted subgroups (`noise_detector` high suspect concentration inside the dropped group, per B5b) to label cleaning only when noise is moderate (see C3 finding below).

- **C3 — Which Noise Repair Works for Which Cause (measured across 5 model families & 3 datasets with 95% bootstrap CIs):**
  - **Low global label noise (`5%`, `10%`, `n=30` each) or clean data (`n=30`):** Regularized baseline classifiers resist low label noise; dropping (`10%` cap) or aggressive downweighting slightly hurts mean VALIDATION accuracy (`-0.0037` to `-0.0109` on clean/low-noise; `relabel_0.90` stays near `0` at `-0.0001` to `-0.0020`). Prefer keeping baseline or conservative relabelling when noise is low.
  - **Moderate/high global label noise (`20%`, `30%`, `n=30` each):** Cleaning wins clearly.
    - At `20%` noise: `drop_0.5x` removes `9.4%` (`81.8%` flip precision, `53.3%` win rate), `drop_1.0x` hits `10.0%` cap (`81.2%` precision, `50.0%` win rate, `+0.0016`), `relabel_0.90` gains `+0.0051` [`+0.0002`, `+0.0108`], and `downweight_0.20` hits `46.7%` (`+0.0010`).
    - At `30%` noise: `downweight_0.20` performs best (`24/30 = 80.0%` [`63.3%`, `93.3%`], mean `+0.0223` [`+0.0121`, `+0.0338`], median `+0.0192`) because it downweights all `33.1%` uncapped OOF suspects without losing data, whereas `drop_0.5x`/`drop_1.0x` are safety-capped at `10.0%` (`20/30 = 66.7%` [`50.0%`, `83.3%`], mean `+0.0137`, median `+0.0148`, `82.7%` flip precision). `relabel_0.90` is too conservative under heavy noise (`0.1%` relabelled, `16.7%` win rate).
  - **Severe (`60%`) subgroup-localized label corruption (`subgroup_drop` `label_flip`, `n=45` materialized):** When >50% of a minority subgroup's TRAIN labels are flipped, OOF k-fold probabilities inside that subgroup are themselves inverted, limiting OOF noise cleaning (`resample_subgroup_drop` `18/45 = 40.0%`, target `-0.0090`; `drop_suspect_labels` `40.0%`, `-0.0065`; `downweight_noise` `37.8%`, `-0.0067`; `relabel_high_conf` `6.7%`, `-0.0018`, with overall/other deltas near zero). Chooser/Verifier should rely on VALIDATION gating and keep baseline when candidate cleaning degrades validation.

---

## Task log (newest first)

- **2026-12-04 — C3 (`repairs/noise_repairs.py`):** Extracted shared uncapped `compute_oof_noise_ranking` helper in `detectors/noise_detector.py` (never using `Finding.suspect_row_ids` capped suspects), updated `repair_max_drop_fraction` default to `0.10` in `settings_loader.py` & `.env.example`, moved `supports_sample_weight` to `repairs/base.py`, and implemented/registered `DropSuspectLabelsRepair`, `RelabelHighConfRepair`, `DownweightNoiseRepair`, and `ResampleSubgroupRepair` in `src/modelmedic/repairs/noise_repairs.py`. Added comprehensive unit, weight-routing (sklearn/XGB/LGBM/CatBoost), determinism, cap/threshold, black-box/vault isolation, and 30+/45-scenario empirical tests in `tests/test_noise_repairs.py`.

- **2026-12-04 — C2b (`subgroup_underrepresented` injector & fair subgroup repair benchmark):** Added `inject_subgroup_underrepresented` and `mode="subgroup_underrepresented"` on `inject_subgroup_drop` in `src/modelmedic/injectors/subgroup_drop.py` (removes seeded fraction of target group from TRAIN only, leaving labels untouched and VAL/VAULT/TEST clean, vault-independent parameter choice), plus unit/hash/vault tests in `tests/test_injectors.py`. Re-measured `subgroup_reweight`, `group_balance(oversample)`, and `group_balance(undersample)` across 5 model families and 3 datasets without modifying repair logic (`56` materialized `subgroup_underrepresented` scenarios vs `60` materialized `label_flip` scenarios); recorded repair-cause guidance above.

- **2026-12-04 — C1 + C2 (`repairs/base.py`, `repairs/registry.py`, `repairs/subgroup_repairs.py`):** Implemented `BaseRepair` ABC with typed parameter defaults/ranges, deterministic seed + `n_jobs` + `memory_limit_mb`/`sampler` support, safe `RepairStatus.FAILED` handling (capability, invalid params, timeouts, OOM), and `RepairRegistry.for_failure_and_model()` hiding refittable repairs from `BLACK_BOX` adapters. Implemented `SubgroupReweightRepair` (inverse group frequency weights scaled by multiplier, routing `sample_weight` through sklearn Pipelines, XGBoost, LightGBM, CatBoost) and `GroupBalanceRepair` (oversample/undersample writing a new row-IDs Parquet without modifying original adapter/data files or manifest hash). Evaluated across 8 materialized subgroup-drop scenarios (gap > `0.05`: reweight improved `3/8 = 37.5%`, mean target `-0.0056`; oversample `2/8 = 25.0%`, `-0.0026`; undersample `1/8 = 12.5%`, `-0.0038`) and 4 clean scenarios (honest measured target deltas `0.0000` to `+0.0294`, mean `+0.0074`). Static vault guard and runtime isolation verified in `tests/test_repairs.py`.

- **2026-12-04 — Alembic URL percent-escaping & DB error redaction:** Fixed `ValueError: invalid interpolation syntax` when passing URL-encoded passwords (e.g. `%40`) to Alembic `Config.set_main_option` by adding shared helpers `alembic_safe_url`, `build_alembic_config`, `redact_db_url`, and `redact_db_error` in `src/modelmedic/db/engine.py` and switching both test callers (`tests/test_db.py`, `tests/test_api_sse.py`) to them. Wrapped `get_engine`, `alembic/env.py` migration runners, and `test_mysql_live_migration_optional` failure paths to mask credentials. Added unit tests for special-character URL-encoded password round-trips and password masking on failed connections/migrations, and set `asyncio_default_fixture_loop_scope = "function"` in `pyproject.toml`.

- **2026-12-03 — MySQL setup helper (`scripts/setup_mysql.ps1`):** Created interactive PowerShell setup helper using `Read-Host -AsSecureString`, temp restricted-ACL MySQL option file cleaned up in `finally`, idempotent `modelmedic`/`modelmedic_test` database and `modelmedic_user@localhost` provisioning, URL-encoded `.env` updates (never modifying tracked files), `alembic upgrade head`, `pytest -q -m mysql`, and `git check-ignore`/`git status` verification. Added `MySQL setup` section to `README.md` and unit tests (`tests/test_setup_mysql_script.py`) covering URL-encoding, `.env` line replacement, and secret guards without touching live MySQL.

- **2026-12-03 — Runtime MySQL-only enforcement (`D-M2-04`):** Enforced `DATABASE_URL=mysql+pymysql://...` across `settings_loader.py`, `db/engine.py`, `alembic/env.py`, and FastAPI `lifespan` startup in `api/main.py` (failing immediately at startup if unset or non-MySQL). Kept explicit `db_url` SQLite support strictly for unit tests (`pytest -q`) and `@pytest.mark.mysql` on `MYSQL_TEST_URL`. Updated `.env.example`, `.env`, `README.md`, `docs/PROGRESS.md`, `.agents/rules/project-context.md`, `docs/DECISIONS.md` (`D-M2-04`), and tests.

- **2026-12-03 — M2-LLM (`llm/client.py` & `scripts/llm_smoke.py`):** Added provider-agnostic OpenAI-compatible HTTP client using `httpx` with `llm_enabled=False` default, NVIDIA primary / Groq fallback URLs, unhardcoded model names, retry/backoff on timeouts/429/5xx/transport errors, `LLMUnavailable` safe return, sliding-window RPM rate limiter, `SecretStr` redaction across all logs/errors, settings validation when enabled, manual smoke script `scripts/llm_smoke.py`, and recorded `D-M2-03` in `docs/DECISIONS.md`. Tested with `httpx.MockTransport`, secret-redaction checks, rate-limiter tests, and static vault guard.

- **2026-12-03 — B5b (sharpened detector scoring & 823-cell full-grid run):** Added `realized_subgroup_gap` + per-model realized-gap power buckets (`subgroup_detector` caught `66/69 = 95.65%` of real gaps > `0.05` with size >= `30`, and `100%` of drops `>= 0.10`), added returned-suspect group concentration (`scipy.stats.binomtest`) to `noise_detector` separating `subgroup_drop` (`mean=84.49%`, `95.74%` significant at `p < 0.01`) from uniform `noisy_labels` (`mean=53.16%`, `0.97%` at `p < 0.01`), split noise rate error by severity (valid `< 0.50` MAE `0.0256`, precision `82.1%`; `>= 0.50` marked outside valid range), and ran the full grid (`823/1056` cells in `360.95s` budget incl. `156` clean cells: FP `1/156` subgroup `0.6%` [`0.1%..3.5%`], `3/156` noise `1.9%` [`0.7%..5.5%`], `0/156` shift `0.0%` [`0.0%..2.4%`]).

- **2026-12-03 — B5 (`detectors/scoring.py`):** Implemented VAULT/TEST-safe detector scoring harness (`score_detectors`, `build_detector_scenario_grid`, `summarize_detector_scores`, `format_detector_score_summary`) across `subgroup_drop`, `noisy_labels`, `data_shift`, and `clean` over 5 severities (`0.05..0.70`), 3 datasets (`synth_binary`, `synth_multiclass`, `sklearn_breast_cancer`), and 3 model families (`logreg`, `random_forest`, `hist_gbm`), saving CSV output under `data/` with configurable `detector_scoring_time_budget_sec` and `detector_scoring_full_grid`. Measured 96-cell grid (`78.88s`): clean FP `0/21` (`0.0%`, Wilson `[0.0%, 15.5%]`) for all 3 detectors; `min_sev>=80%` of `0.05` (noise), `0.15` (shift), `None` (subgroup_drop max `60%` at `0.50/0.70`); localization `1.000` (subgroup), `0.6711` / MAE `0.0769` (noise), `1.000` prec / `0.8991` recall (shift); median/max times `0.026/0.043s` (subgroup), `0.238/0.484s` (noise), `0.502/0.569s` (shift).

- **2026-12-03 — Subgroup bootstrap resolution fix (`subgroup_detector`):** Scaled effective bootstrap resamples to `max(verifier_bootstrap_resamples, ceil(5 * n_eligible / alpha))` bounded by new setting `detector_subgroup_max_resamples=2000`, and reported `bootstrap_resamples_used` on `SubgroupInspectionResult` and `Finding`. Verified 40 eligible groups used `2000` resamples with max CI lower-bound difference `0.0017` across seeds, test-file runtime stayed `23.41s` vs `23.55s` before, 50-seed clean FP remained `0/50` (`0.0%`), and injected detection remained `8/8` (`100.0%`).

- **2026-12-03 — B1b Bonferroni fix (`subgroup_detector`):** Applied Bonferroni across ALL eligible groups (`n_groups_eligible`) before the `detector_max_groups` cap instead of after, reporting both `n_groups_eligible` and `n_groups_tested`. Verified 30 eligible / cap-10 uses correction for 30, 50-seed clean false-positive rate with numeric binning + pairwise + active cap measured `0/50` (`0.0%`, 95% Wilson CI `[0.0%, 7.1%]`), and injected subgroup-drop detection remained `8/8` (`100.0%`), numeric drop (`income=q1`, gap `0.519`), and beyond-20 small weak group (`region=g24_weak`).

- **2026-12-03 — B1b (`subgroup_detector` group selection):** Added TRAIN-quantile binning for continuous numeric sensitive columns (`detector_subgroup_n_bins=4`), optional pairwise subgroup testing (`detector_subgroup_pairwise=False`), lowest-validation-accuracy selection when groups exceed `detector_max_groups` (reporting `n_groups_tested` and `n_groups_dropped_by_cap`), and Bonferroni control across tested groups. Verified low-income numeric bin drop (`income=q1[10.19,34]`, gap `0.519`), small weak group beyond top-20 by size found (`region=g24_weak`, `val_size=38`, `tested=20`, `dropped_by_cap=5`), and `1/20` (`5.0%`) clean false-positive rate over 20 seeds.

- **2026-12-03 — B4 (`diagnostics/`):** Implemented `error_diag.py` (validation error concentration by class confusion, sensitive/listed column slices with bootstrap CIs, and low/medium/high confidence bins), `fairlearn_diag.py` (per-group accuracy, recall, selection rate with lazy `fairlearn` import and matching core fallback), `shap_diag.py` (sampled SHAP with explicit skipped reasons for `BLACK_BOX`, non-tree/linear models, or missing `shap`), and `run_diagnostics` + `compute_permutation_importance` in `diagnostics/__init__.py` returning factual `Diagnosis` without picking repairs. Added `detector_perm_repeats` and `detector_perm_max_rows` settings. Tested absent optional libs, subgroup error concentration (`group=B` error rate `0.512` vs `0.250`), confident noisy-label errors (`90.9%` confident, mean `0.965`), black-box SHAP skip, `fairlearn`/core parity, and `100k`-row sampled runtime (`4.27s`).

- **2026-12-03 — B3 (`shift_detector`):** Implemented TRAIN vs VALIDATION covariate-shift detector (`inspect_data_shift`, `detect_data_shift`) using features only (never labels, models, vault, or test). Computed numeric PSI (quantile bins from TRAIN) + two-sample KS, categorical PSI (with explicit `__UNSEEN__` bucket) + chi-square, explicit missingness rate checks, Benjamini-Hochberg FDR adjustment requiring both PSI/missingness effect size and adjusted p-value significance, a cross-validated domain classifier with bootstrap AUC CI and top separating feature importances, and a separate non-blocking label-prior note. Added `detector_shift_alpha`, `detector_shift_n_bins`, `detector_shift_missing_gap_threshold`, and `detector_shift_prior_gap_threshold` settings. Verified `6/6` (100.0%) detection across small/medium/large shifts (`100.0%` feature precision & recall), unseen categories, missingness jumps, single-feature localization, and `0/20` (0.0%) false positives at both `n=1,000` and sampled `n=100,000`.

- **2026-12-03 — B2 (`noise_detector`):** Implemented out-of-fold confident-learning noisy-label detector (`inspect_noisy_labels`, `detect_noisy_labels`) reading TRAIN only (via `PublicSplitManifest` / `data.sampler`, never VAULT/TEST), cloning refittable adapters across `detector_noise_kfold` folds and marking `BLACK_BOX` adapters with `"lower confidence: model saw these rows in training"`. Added per-class thresholds, disagreement ranking, suspect row ID cap (`detector_noise_max_suspects`), per-class rates, threshold-excluding bootstrap CI gating (`detector_noise_rate_threshold`), memory/n_jobs limits, and extracted shared detector split helpers into `detectors/_shared.py`. Tested `8/8` (100.0%) detection across 5%/10%/20%/30% injected noise (`MAE=0.0223`, mean top-K precision `77.8%`), `0/20` (0.0%) clean false positives, black-box marker, multiclass, and sampling caps.

- **2026-12-03 — B1 (`subgroup_detector`):** Implemented subgroup performance-drop detector (`detect_subgroup_drop` and `inspect_subgroups`) reading TRAIN and VALIDATION only, using `predict_proba` only on binary and multiclass targets for both refittable and black-box adapters. Added Bonferroni-adjusted stratified bootstrap CIs, minimum group size check (`too small to judge`), and threshold + non-zero-gap gating returning `Finding`. Tested VAULT/TEST isolation, undersized groups, binary/multiclass + black-box/refittable modes, sampling flag, `8/8` (100.0%) detection/localization on injected subgroup-drop scenarios, and `0/20` (0.0%) false positives across 20 clean seeds.

- **2026-12-03 — A1 review fixes:** Switched M2 frozen contract sequence fields (`affected_columns`, `findings`, `tried_repairs`, `feature_vector`, `masked_repairs`) to immutable `tuple`s, excluded `RepairResult.candidate_adapter` from DB/JSON serialization (`exclude=True`), added the upper bound (`<= 1.0`) on `verifier_max_harm_tolerance`, recorded `MYSQL_TEST_URL` as `D-M2-02` in `docs/DECISIONS.md`, and added tests for contract immutability, adapter exclusion, aggregate-only vault results, and out-of-range settings.
- **2026-12-03 — A1 (`types.py` contracts & prefixed settings):** Added frozen Pydantic contracts (`ConfidenceInterval`, `Finding`, `Diagnosis`, `RepairStatus`, `RepairAction`, `RepairResult`, `VerificationResult`, `ChooserContext`, `ChooserDecision`) with validation and zero vault-data fields, added M2 prefixed settings (`detector_`, `repair_`, `verifier_`, `chooser_`, `stop_`) to `settings_loader.py` and `.env.example`, recorded `D-M2-01` (optional `explain` extra for `fairlearn`/`shap`) and `D-M4-01` in `docs/DECISIONS.md` and `docs/PLAN.md`, and verified with `tests/test_contracts_m2.py`, `ruff check .`, and `pyrefly check`.

---

## Failures and blockers

### Known detector limitations measured in B5 / B5b
- **`subgroup_drop` power curve vs realized gap (`min_sev>=80%` = `None`, but `66/69 = 95.65%` caught when realized gap > `0.05`):** Additive `logreg` had `<0.03` realized gap in `73/75` cells (symmetric group flips barely alter additive linear predictions); on `random_forest`/`hist_gbm`/`xgboost`, `100%` of realized drops `>= 0.10` and `83.3%` in `0.05-0.10` were caught. **Controlling settings:** `detector_subgroup_gap_threshold`, `detector_min_group_size`.
- **`noise_detector` cross-triggered on `83.6%` of `subgroup_drop` scenarios:** Because `inject_subgroup_drop` corrupts real `TRAIN` labels in one subgroup, `noise_detector` detects them; its new `suspect_concentration_group` + `binomtest` separates them cleanly (`95.7%` vs `0.97%` significant at `p < 0.01`). **Controlling setting:** `detector_noise_rate_threshold`.
- **`noisy_labels` at `0.05` severity reached `66.7%` (`min_sev>=80%` = `0.15`) and `data_shift` at `0.15` reached `54.6%` (`min_sev>=80%` = `0.30`) on smaller datasets:** At `n_train ~ 341` (`sklearn_breast_cancer`), 5% flips (~17 rows) yields a wide 95% CI whose lower bound can dip below `0.025`; at `0.05–0.15` shift on 8-feature `breast_cancer`, fewer features clear `PSI > 0.20`. **Controlling settings:** `detector_noise_rate_threshold`, `detector_shift_psi_threshold`.
- **Flip rates `>= 0.50` are outside `noise_detector`'s valid range:** `0.50` (`MAE=0.0581`) and `0.70` (`MAE=0.2583`) break majority-class learnability; valid range (`< 0.50`) MAE is `0.0256` (`0.0123` at `0.05`, `0.0240` at `0.15`, `0.0407` at `0.30`). **Controlling settings:** `detector_noise_rate_threshold`, `detector_noise_kfold`.
- **Full-grid budget cap:** Default `detector_scoring_time_budget_sec=300.0` (test run used `360.0s`) completed `823/1056` cells (`156/156` clean cells + `667` injected cells) before stopping cleanly at budget. **Controlling setting:** `detector_scoring_time_budget_sec`.

---

## Decisions and deviations

- **D-M4-01** (2026-12-03): Added optional Milestone 4 (image-model support via embeddings) to `docs/PLAN.md`, gated until the tabular pipeline, benchmarks, dashboard/chatbot, and report draft are complete.
- **D-M2-01** (2026-12-03): Core B4 diagnostics use `sklearn.inspection.permutation_importance` and exact per-group metrics; `fairlearn` and `shap` are optional extras (`[project.optional-dependencies].explain`) imported lazily with fallback.
- **D-M2-02** (2026-12-03): Standardized on `MYSQL_TEST_URL` as the optional live-MySQL test environment variable.
- **D-M2-03** (2026-12-03): Added provider-agnostic OpenAI-compatible LLM client (`src/modelmedic/llm/client.py`), disabled by default (`llm_enabled=False`), never invoked in the Verifier or stop rules.
- **D-M2-04** (2026-12-03): Made `DATABASE_URL` (`mysql+pymysql://...`) mandatory for all runtime paths (API, pipeline, Alembic CLI, scripts); SQLite is strictly for isolated unit tests and `@pytest.mark.mysql` uses `MYSQL_TEST_URL`.

---

## How to resume

**Next task:** Group C (`C1` — `repairs/base.py` & `repairs/registry.py`).
**Half-done:** None — Group B (`B1`–`B5`) is complete.
**Command to run first after resuming:** `.venv\Scripts\python.exe -m pytest -q`
**Key context:** Milestone 1, M2 Group A, and M2 Group B are verified on `Shiba-m2`. **Reminder:** run `graphify update .` after finishing each group.
