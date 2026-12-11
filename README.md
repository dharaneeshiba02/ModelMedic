# ModelMedic (RECLAIM)

**ModelMedic** is an agentic debugging and repair system for **tabular classification** models (`.pkl`, `.joblib`, or native XGBoost/LightGBM/CatBoost model files paired with a CSV/Parquet dataset and dataset settings). Given a trained classifier that is underperforming or drifting, ModelMedic runs deterministic detectors and diagnostics, selects targeted repairs via a policy or contextual bandit, verifies at most one candidate on a locked **VAULT** holdout split, and either proposes an accepted candidate for human approval (`ACCEPTED_AWAITING_APPROVAL`) or safely keeps the original model (`NO_SAFE_REPAIR_ORIGINAL_KEPT`).

**RECLAIM** (*Reasoning Engine for Continuous Learning, Analysis and Intelligent Model Repair*) is the research title for the project. In RECLAIM, *continuous learning* refers strictly to the **Smart Chooser** contextual bandit updating its repair-selection policy from logged past runs in MySQL — repaired ML models are **never** updated online in production.

**What ModelMedic is not:**
- It is **not** an AutoML or general model-training platform; it applies targeted, auditable repairs to an existing tabular classifier.
- **Scope:** Tabular classification only (`binary` and `multiclass`). Regression models are rejected (`UnsupportedModelError`), and image classification via frozen embeddings is a gated optional extension (**Milestone 4**), **not built**.
- **No LLM in decisions:** The optional LLM client (`llm/client.py`) is disabled by default (`LLM_ENABLED=false`) and is never used by detectors, the Verifier, stop rules, or accept/reject gates.

---

## Milestone Status

| Milestone | Scope | Status |
| --- | --- | --- |
| **M1 — Foundation** | 4-way splits & VAULT guard (`data/`), model adapters (`adapters/`), failure injectors (`injectors/`), MySQL 8 + Alembic schema (`db/`), baseline trainer, FastAPI + SSE skeleton (`api/`) | **Done** |
| **M2 — Core Repair & Benchmark** | Detectors (`detectors/`), diagnostics (`diagnostics/`), repairs & isolated runner (`repairs/`), deterministic VAULT Verifier & stop rules (`verifier/`), Smart Chooser bandit & offline grid (`chooser/`), end-to-end pipeline (`pipeline/`), powered 99-scenario benchmark, scaling harness & report exporter (`benchmark/`), OpenAI-compatible LLM client (`llm/client.py`) | **Done** |
| **M3 — LLM Arms & Dashboard** | LLM chooser arms & comparison vs playbook, multi-provider LLM grounding & number checker (`llm/grounding.py`, `llm/number_checker.py`), LangGraph agent orchestration (`agents/`), full FastAPI + React/Vite dashboard integration, model-family-switch repair, labeled recent-data shift repair | **Planned (not built)** |
| **M4 — Image Embeddings** | Frozen-backbone image embedding adapter + replacement-head repair (strictly gated until M3 is complete) | **Optional / Not started** |

---

## How It Works

ModelMedic splits every dataset deterministically into four disjoint parts (**default 50 / 15 / 20 / 15**):
1. **`TRAIN` (50%)**: Used by noise detection (out-of-fold) and by refittable repairs (reweighting, resampling, label cleaning, importance reweighting).
2. **`VALIDATION` (15%)**: Used by subgroup/shift detectors, diagnostics, threshold post-processing, chooser rewards, stop rules, and Critic sanity checks.
3. **`VAULT` (20%)**: Only the deterministic Verifier reads VAULT labels and predictions, once per `run_id`, through `VaultAccess`. Scenario construction may apply a feature-only transform to VAULT rows; its callback receives feature columns only, never labels or row IDs. No detector, diagnostic, repair, or chooser reads VAULT labels or predictions. The guard is a **software guard** against accidental leakage, not a cryptographic or OS-level security boundary.
4. **`TEST` (15%)**: Held out strictly for final benchmark reporting (`benchmark/runner.py`); never used during pipeline decisions or chooser training.

### Pipeline Flow (Mermaid)

```mermaid
flowchart TD
    D["Dataset + Model"] --> S["4-Way Split: TRAIN 50% / VAL 15% / VAULT 20% / TEST 15%"]
    S --> DET["Detectors (TRAIN & VAL only): subgroup, noise, shift"]
    DET -->|"No findings"| NOF["NO_FAILURE_DETECTED (original kept)"]
    DET -->|"Findings"| DIAG["Diagnostics (VAL/TRAIN sample): error, Fairlearn, SHAP/perm"]
    DIAG --> CH["Chooser (fixed_playbook / fixed_playbook_v2 / smart bandit / random)"]
    CH -->|"STOP or budget/plateau"| CRIT["Deterministic Critic (VAL sanity check)"]
    CH -->|"Select action"| REP["Execute Repair (isolated process/inproc on TRAIN/VAL)"]
    REP -->|"VAL reward + Stop Rules"| CH
    CRIT -->|"Veto"| VETO["CRITIC_VETO (original kept)"]
    CRIT -->|"Pass"| VER["Deterministic Verifier (reads VAULT once per run)"]
    VER -->|"gain >= margin, CI > 0, harm <= 0.02"| ACC["ACCEPTED_AWAITING_APPROVAL"]
    VER -->|"Otherwise"| REJ["NO_SAFE_REPAIR_ORIGINAL_KEPT"]
```

### Pipeline Flow (ASCII)

```text
Dataset + Model
  └── 4-Way Split: TRAIN (50%) | VALIDATION (15%) | VAULT (20%) | TEST (15%)
        │
        ├──> Detectors (TRAIN & VAL only: subgroup, noise, shift)
        │      ├── no findings ──> NO_FAILURE_DETECTED (original kept)
        │      └── findings ─────> Diagnostics (error, Fairlearn/core, SHAP/perm)
        │                            │
        │                            v
        │                    [Repair Loop: Chooser <──> Execute Repair]
        │                     - Updates on VALIDATION reward
        │                     - Stop rules: patience=3, max_attempts, time cap
        │                            │
        │                            v
        │                    Deterministic Critic (VALIDATION only)
        │                      ├── veto ──> CRITIC_VETO (original kept)
        │                      └── pass ──> Deterministic Verifier (VAULT, read ONCE)
        │                                     ├── accept ──> ACCEPTED_AWAITING_APPROVAL
        │                                     └── reject ──> NO_SAFE_REPAIR_ORIGINAL_KEPT
        └──> TEST (15%): benchmark reporting only (never seen by pipeline/chooser)
```

---

## Measured Results (Milestone 2)

Headline measurements from the **99-scenario powered end-to-end benchmark** (`20,000` rows on `synth_binary_subpop` and `synth_multiclass_subpop`, `1,400` natural rows on `synth_credit_tabular`; `5` model families; `50/15/20/15` split; `500`-resample `95%` bootstrap CIs; full tables and charts in [docs/reports/M2_benchmark_report.md](docs/reports/M2_benchmark_report.md)):

| Policy | N | Accepted | Accept Rate [95% CI] | Mean Final Gain [95% CI] | Targeted TEST+ Share [Wilson 95% CI] | Accepted Targeted TEST Gain [95% CI] |
| --- | ---: | ---: | --- | --- | --- | --- |
| `do_nothing` | 99 | 0 | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` |
| `fixed_playbook` | 99 | 25 | **25.3%** `[17.2%, 33.3%]` | **+0.0214** `[+0.0135, +0.0299]` | 96.0% `[80.5%, 99.3%]` | +0.0766 `[+0.0600, +0.0958]` |
| `smart` | 99 | 21 | 21.2% `[12.1%, 29.3%]` | +0.0161 `[+0.0089, +0.0230]` | 100.0% `[84.5%, 100.0%]` | +0.0744 `[+0.0551, +0.1000]` |
| `smart@0.01` | 99 | 18 | 18.2% `[11.1%, 25.2%]` | +0.0143 `[+0.0075, +0.0224]` | 100.0% `[82.4%, 100.0%]` | +0.0810 `[+0.0568, +0.1053]` |
| `try_everything` | 99 | 24 | 24.2% `[16.2%, 32.3%]` | +0.0217 `[+0.0140, +0.0304]` | 95.8% `[79.8%, 99.3%]` | +0.0862 `[+0.0687, +0.1029]` |
| `random` | 99 | 15 | 15.2% `[8.1%, 22.2%]` | +0.0093 `[+0.0046, +0.0150]` | 100.0% `[79.6%, 100.0%]` | +0.0498 `[+0.0327, +0.0720]` |

- **Accept rates by stratum:** The injected-failure set has `69` scenarios: noise `28`, shift `28`, and subgroup `13`. Subgroup has only `13` scenarios because subgroup drops rarely appear with tree models.

| Policy | All 99 | Injected 69 | Clean 30 | Clean false alarms | Clean false accepts |
| --- | ---: | ---: | ---: | ---: | ---: |
| `do_nothing` | 0/99 (0.0%) | 0/69 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) |
| `fixed_playbook` | 25/99 (25.3%) | 24/69 (34.8%) | 1/30 (3.3%) | 6/30 (20.0%) | 1/30 (3.3%) |
| `random` | 15/99 (15.2%) | 15/69 (21.7%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `smart` | 21/99 (21.2%) | 21/69 (30.4%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `smart@0.01` | 18/99 (18.2%) | 18/69 (26.1%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `try_everything` | 24/99 (24.2%) | 24/69 (34.8%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |

- **Setting sensitivity:** `smart@0.01` gave `18/99` accepts here versus `19/99` previously, a one-scenario flip at scenario `23` (`noise`, `lightgbm`), probably from model fits changing with `n_jobs`; borderline decisions are sensitive to that setting.
- **Detector power & false positives:** Targeted power reached `100%` on materialized subgroup drops (`gap > 0.05`), `>=20%` label noise, and `data_shift_tilt`. On the `30` G1 clean scenarios: `shift_detector` had `0/30` (`0.0%`) false positives; on `clean, well-specified` runs (`n=24`), `subgroup_detector` and `noise_detector` each had `1/24` (`4.2%`, Wilson `[0.7%, 20.2%]`), whereas on `clean, misspecified` runs (`n=6`, `logreg` on nonlinear subgroup data), both fired `4/6` (`66.7%`, Wilson `[30.0%, 90.3%]`).
- **Verifier calibration:** `0/105` (`0.0%`, Wilson `[0.0%, 3.5%]`) false accepts and `0/108` (`0.0%`, `[0.0%, 3.4%]`) Winner's Curse false accepts (measured with `verifier_bootstrap_resamples=200`, the code default, not `100`). Increasing VAULT allocation from `10%` to `20%` increased True Accept Rate from `10.0% -> 33.3%` on `30%` noise and `6.7% -> 20.0%` on subgroup underrepresentation.
- **Benchmark settings:** The G1 medium benchmark used `repair_isolation="inproc"` (so no hard-kill subprocess timeout in the benchmark), `verifier_bootstrap_resamples=100` (vs default `200`), `chooser_max_attempts=3`, `detector_min_group_size=30`, and `seed=42`. *(Note: `fixed_playbook_v2` and the extra `>=10,000`-row `synth_credit_tabular_10k` stratum were added after this 99-scenario run and have no benchmark numbers yet.)*

### Why 25/99

Decomposition of the `99`-scenario `fixed_playbook` run from [scripts/why_25_of_99.py](file:///d:/Project%20Phase%20II/ModelMedic/scripts/why_25_of_99.py) (classes: **(a)** bug, **(b)** repair/routing weakness, **(c)** benchmark-design issue, **(d)** Verifier calibrated as designed):

| Cause / Outcome | `fixed_playbook` | `try_everything` | Class & Explanation |
| --- | ---: | ---: | --- |
| **ACCEPTED** | 25 | 24 | — (`shift` 16, `noise` 6, `subgroup` 2, `clean` 1 under `fixed_playbook`) |
| **No failure detected** | 25 | 25 | **(c)/(d)** `24/30` clean scenarios rightly skipped; `1/13` subgroup had `<0.05` gap on full VAL. |
| **B2: gain < 0.01 & CI includes 0** | 15 | 18 | **(b)** `fixed_playbook` spent all 3 attempts on `downweight_noise` for asymmetric noise (`s51`, `s346`); **(c)/(d)** model robust to `20%` noise. |
| **B4: gain too small & harm > 0.02** | 10 | 10 | **(c)** Out-of-support `mean_scale` shift unrepairable without labeled shifted data + `logreg` misspecification; **(d)** harm guard. |
| **B2b: gain >= 0.01 but CI includes 0** | 8 | 8 | **(c)** All `8/8` on `synth_credit_tabular` (`1,400` rows, `~280` VAULT rows -> wide 95% CIs); **(d)** calibrated CI rule. |
| **B3: harm elsewhere > 0.02** | 7 | 7 | **(b)** `subgroup_reweight@2.0` / `resample_subgroup` excess harm; **(c)** `logreg` misspecification (`s9042`, `s9057`). |
| **A: no VAL improvement** | 6 | 6 | **(c)/(d)** Mild noise / unrecoverable shift; VAULT not read. |
| **Critic veto / B2c (< 0.01 margin)** | 3 | 1 | **(b)** `s246` vetoed on `drop_suspect_labels` before reaching `threshold_postprocess`. |
- **Scaling:** Medians `1.5 s` (`1k`), `1.8 s` (`10k`), `3.2 s` (`100k`) for the full pipeline (`3` repeats, warm-up excluded, one idle laptop); several stages are capped so this does not show scaling beyond `100k`; `1M` (`--include-1m`) not run. **Memory:** process resident memory, measured in one process, includes earlier runs (max seen `727.7 MB`).

### Where It Did Not Work / Limitations
1. **Learned chooser vs. fixed playbook:** On the `99`-scenario G1 end-to-end benchmark, `smart` beat `random` (`+0.0068`, CI `[+0.0005, +0.0131]`), but **lost to `fixed_playbook`** (`-0.0053`, CI `[-0.0098, -0.0009]`), which encodes our own measured empirical findings.
2. **Noise detector confuses model misspecification with label noise:** On `clean, misspecified` runs (`logreg` on `synth_binary_subpop`/`synth_multiclass_subpop`), `noise_detector` fired on `4/6` (`66.7%`, Wilson `[30.0%, 90.3%]`) at `10.1%–18.7%` estimated noise with `0.72–0.75` group concentration, vs `1/24` (`4.2%`, `[0.7%, 20.2%]`) on `clean, well-specified` runs.
3. **Subgroup scenarios rarely materialize for boosted models:** The benchmark has only `13` subgroup scenarios because subgroup drops rarely appear with tree models. Materialization was `hist_gbm` (`1/12 = 8.3%`), `lightgbm` (`1/12 = 8.3%`), `xgboost` (`2/12 = 16.7%`), and `random_forest` (`3/12 = 25.0%`) vs `logreg` (`6/7 = 85.7%`).
4. **Quota shortfalls (`6` per `family x model`):** `noise` (`logreg` `5/6`, `random_forest` `5/6`), `subgroup` (`random_forest` `3/6`, `xgboost` `2/6`, `hist_gbm` `1/6`, `lightgbm` `1/6`), and `shift` (`logreg` `5/6`, `hist_gbm` `5/6`) fell below quota within `12` tries.
5. **Out-of-support feature shift:** `mean_scale` shifts outside training support cannot be repaired by importance reweighting or thresholds without labeled recent data.
6. **Model misspecification:** Linear `logreg` cannot fit opposite slopes across two subgroups simultaneously without `>2%` majority-group harm, and ModelMedic has no model-family-switch repair yet.
7. **Small holdout size power:** At `10%` holdout, Verifier true accept rate was `6.7%–10.0%` (improving to `20.0%–33.3%` at `20%` holdout); Verifier power depends directly on VAULT sample size.
8. **Setting-sensitive borderline decisions:** `smart@0.01` gave `18/99` accepts here versus `19/99` previously; the one-scenario flip was scenario `23` (`noise`, `lightgbm`), probably from model fits changing with `n_jobs`.
9. **Row-based splits:** Splits are by row, so duplicate or entity-linked records can cross split boundaries. Group-aware splitting is planned for Milestone 3.

---

## Supported Models & Pickle Safety

- **Refittable models (`AdapterLevel.REFITTABLE`):** `scikit-learn` classifiers/pipelines, `XGBoost` (sklearn API + native `.json`/`.ubj`), `LightGBM` (sklearn API + native `.txt`), and `CatBoost` (sklearn API + native `.cbm`).
- **Black-box models (`AdapterLevel.BLACK_BOX`):** Raw `xgboost.Booster` or prediction-only wrappers support detection, diagnostics, and **post-processing threshold repair only** (`ThresholdPostProcessRepair`). Refitting repairs are masked out automatically.
- **Pickle warning (`trust_pickle`):** `load_model_adapter(path, *, trust_pickle=False)` refuses `.pkl` / `.joblib` files by default (`UnsafeModelFileError`) because Python pickle deserialization can execute arbitrary code. Prefer native model formats (`.json`, `.txt`, `.cbm`) or pass `trust_pickle=True` only for files you created or trust.

---

## Quick Start (Windows PowerShell)

1. **Create and activate a Python 3.12 virtual environment, then install dependencies:**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -e ".[dev]"
   ```
   Optional extras:
   ```powershell
   # Optional Fairlearn & SHAP diagnostics (core permutation importance works without these)
   python -m pip install -e ".[dev,explain]"
   # Optional matplotlib charts for build_report.py
   python -m pip install -e ".[dev,report]"
   ```

2. **Create `.env` from `.env.example`:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` to set `DATABASE_URL` (MySQL 8) and optional `MYSQL_TEST_URL` (must end with `_test`). Leave `LLM_ENABLED=false` (the LLM client is off by default and is never used in pipeline decisions). Never commit `.env` or real API keys.

3. **Set up MySQL 8 (optional for `--temp-sqlite` demo and unit tests; required for runtime & `@pytest.mark.mysql`):**
   ```powershell
   .\scripts\setup_mysql.ps1
   ```

4. **Run tests:**
   ```powershell
   # Fast unit + integration suite (excludes slow and live-MySQL unless MYSQL_TEST_URL is set)
   pytest -q
   # Live MySQL 8 migration + CRUD + E2E tests (requires MYSQL_TEST_URL ending in _test)
   pytest -q -m mysql
   # Slow empirical & 1M-row scale tests
   pytest -q -m slow
   ```

5. **Run the Milestone 2 demo:**
   ```powershell
   # Without MySQL (uses a temporary SQLite DB)
   python scripts\demo_m2.py --temp-sqlite
   # With MySQL (uses DATABASE_URL from .env)
   python scripts\demo_m2.py
   ```

6. **Run the benchmark, scaling harness, and report builder:**
   ```powershell
   # Resumable chunked benchmark (default --seed 42 -> data/benchmarks/benchmark_runs_<size>.parquet;
   # custom seeds write _s<seed> and keep separate ledgers under data/benchmarks/.work_<size>_s<seed>/vault_ledger.db)
   python scripts\run_benchmark.py --size medium --out data\benchmarks --seed 42
   # Scaling curve (1k, 10k, 100k rows)
   python scripts\run_scaling.py --sizes 1000 10000 100000 | Tee-Object -FilePath data\benchmarks\scaling_ps.log
   # Build Markdown/CSV/PNG report from newest data/benchmarks/benchmark_runs_*.parquet
   python scripts\build_report.py
   ```
   **Reading logs:** Benchmark and scaling scripts write live progress lines and summaries to `data/benchmarks/benchmark_<size>.log`, `data/benchmarks/scaling.log`, and `data/benchmarks/final_checks.txt` with sensitive strings redacted.

---

## Project Structure

```text
src/modelmedic/
├── config.py        # Runtime/test path helpers
├── types.py         # Frozen Pydantic contracts (Finding, Diagnosis, RepairResult, VerificationResult, PipelineResult)
├── adapters/        # ModelAdapter interface & loaders for sklearn, XGBoost, LightGBM, CatBoost
├── api/             # FastAPI app, /health, SSE event stream, and M1 route skeletons
├── baseline/        # Baseline model training utilities
├── benchmark/       # Datasets, powered G1 E2E runner, scaling profiler, Markdown/CSV/PNG report exporter
├── chooser/         # Context builder, LinUCB/Thompson bandits, reward, baselines, offline grid & replay
├── data/            # CSV/Parquet IO, 4-way split + VAULT guard, chunked sampler, AppSettings loader
├── db/              # SQLAlchemy 2.x engine, ORM models, Repository CRUD, audit log, Alembic support
├── detectors/       # Subgroup, OOF noisy-label, and covariate-shift detectors + scoring harness
├── diagnostics/     # Error slicing, Fairlearn/core group metrics, SHAP/permutation importance
├── injectors/       # Controlled subgroup-drop, noisy-label, and data-shift failure injectors
├── llm/             # Provider-agnostic OpenAI-compatible HTTP client (off by default; no decision authority)
├── pipeline/        # End-to-end S1-S6 run_repair_pipeline orchestrator
├── repairs/         # Whitelisted subgroup, noise, shift, and black-box threshold repairs + isolated runner
└── verifier/        # Deterministic VAULT evaluator, Critic sanity checks, and stop rules
```

---

## Configuration Overview

All runtime settings live in `AppSettings` (`src/modelmedic/data/settings_loader.py`) and load from `.env` (see `.env.example`):
- **Database & storage:** `DATABASE_URL` (`mysql+pymysql://...`, required for runtime), `DATA_DIR`, `MLFLOW_URI`, `MLFLOW_ALLOW_FILE_STORE`.
- **Compute & splits:** `RANDOM_SEED`, `N_JOBS` (`<=2`), `MEMORY_LIMIT_MB`, `MAX_MODEL_FILE_MB`, `SPLIT_RATIOS` (`[0.50, 0.15, 0.20, 0.15]`).
- **Detectors (`DETECTOR_*`):** Subgroup gap/min-size/bins/Bonferroni cap, OOF noise confidence/k-fold/rate threshold, shift PSI/AUC/alpha/missingness thresholds, and sampling caps.
- **Repairs (`REPAIR_*`):** Drop-fraction cap (`0.30`), relabel confidence (`0.90`), min ESS fraction (`0.10`), isolation mode (`process` / `inproc`), attempt budget, and per-repair time limit.
- **Verifier & stop rules (`VERIFIER_*`, `STOP_*`):** `VERIFIER_MIN_GAIN_MARGIN=0.01`, `VERIFIER_MAX_HARM_TOLERANCE=0.02`, `VERIFIER_BOOTSTRAP_RESAMPLES=200`, `VERIFIER_HARM_MODE=point`, `STOP_PATIENCE=3`, `STOP_TIME_CAP_SEC=1800`.
- **Chooser & benchmark (`CHOOSER_*`, `BENCHMARK_*`):** Algorithm (`linucb` / `thompson_sampling`), policy (`smart` / `fixed_playbook` / `random`), `CHOOSER_MAX_ATTEMPTS=3`, grid size, and quotas.
- **LLM (`LLM_*`):** `LLM_ENABLED=false` by default; `LLM_PRIMARY_*` / `LLM_FALLBACK_*` endpoints, timeouts, rate limits.

---

## Security & Privacy Notes

- **Secrets hygiene:** Keep all database credentials and API keys in `.env` (git-ignored). Never commit secrets, `.env`, `data/`, `*.pkl`, `*.joblib`, `*.parquet`, or `mlruns/`.
- **VAULT isolation:** Only the Verifier reads VAULT labels and predictions. Scenario construction may apply a feature-only transform to VAULT rows. `PublicSplitManifest` and `VaultAccess` enforce this as a software guard, not a cryptographic or OS-level isolation boundary.

---

## Team Credits

- Adhithi R
- Dhanavijayan M
- Dharaneesh SN
- Dinesh S

*(Roles to be filled in by the team.)*

---

## License

License TBD (placeholder — add chosen open-source license in `LICENSE`).
