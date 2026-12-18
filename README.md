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

<!-- RESULTS:BEGIN -->
Headline measurements from the `99`-scenario G1 benchmark (`benchmark_runs_medium.parquet`, seed `42`, `50/15/20/15` split, `500`-resample CI; G1 Verifier `verifier_bootstrap_resamples=100` vs separate D2 calibration study `200`; full report in [docs/reports/M2_benchmark_report.md](docs/reports/M2_benchmark_report.md)):

| Policy | N | Accepted | Accept Rate [95% CI] | Mean Final Gain [95% CI] | Targeted TEST+ Share [Wilson 95% CI] | Accepted Targeted TEST Gain [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| `do_nothing` | 99 | 0 | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` | 0.0% `[0.0%, 0.0%]` | +0.0000 `[+0.0000, +0.0000]` |
| `fixed_playbook` | 99 | 25 | 25.3% `[17.2%, 33.3%]` | +0.0214 `[+0.0135, +0.0299]` | 96.0% `[80.5%, 99.3%]` | +0.0766 `[+0.0600, +0.0958]` |
| `random` | 99 | 14 | 14.1% `[7.1%, 21.2%]` | +0.0087 `[+0.0041, +0.0149]` | 100.0% `[78.5%, 100.0%]` | +0.0510 `[+0.0317, +0.0741]` |
| `smart` | 99 | 21 | 21.2% `[12.1%, 29.3%]` | +0.0161 `[+0.0089, +0.0230]` | 100.0% `[84.5%, 100.0%]` | +0.0744 `[+0.0551, +0.1000]` |
| `smart@0.01` | 99 | 18 | 18.2% `[11.1%, 25.2%]` | +0.0143 `[+0.0075, +0.0224]` | 100.0% `[82.4%, 100.0%]` | +0.0810 `[+0.0568, +0.1053]` |
| `try_everything` | 99 | 24 | 24.2% `[16.2%, 32.3%]` | +0.0217 `[+0.0140, +0.0304]` | 95.8% `[79.8%, 99.3%]` | +0.0862 `[+0.0687, +0.1029]` |

- **Accept rates by stratum:** Injected failures contain `69` scenarios (`noise` `28`, `shift` `28`, `subgroup` `13`).
| Policy | All 99 | Injected 69 | Clean 30 | Clean false alarms | Clean false accepts |
| --- | --- | --- | --- | --- | --- |
| `do_nothing` | 0/99 (0.0%) | 0/69 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) | 0/30 (0.0%) |
| `fixed_playbook` | 25/99 (25.3%) | 24/69 (34.8%) | 1/30 (3.3%) | 6/30 (20.0%) | 1/30 (3.3%) |
| `random` | 14/99 (14.1%) | 14/69 (20.3%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `smart` | 21/99 (21.2%) | 21/69 (30.4%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `smart@0.01` | 18/99 (18.2%) | 18/69 (26.1%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |
| `try_everything` | 24/99 (24.2%) | 24/69 (34.8%) | 0/30 (0.0%) | 6/30 (20.0%) | 0/30 (0.0%) |

- **Variability caveat:** Borderline policies (random, smart@0.01) varied by +/-1 scenario between reruns of the same seed (random 15 vs 14, smart@0.01 19 vs 18), consistent with n_jobs-sensitive model fitting.
- **Clean false alarms (G1 vs separate D1 study):** On G1 clean scenarios (`n=30`), `clean, well-specified` false alarms were `2/26` (`7.7%`, Wilson `[2.1%, 24.1%]`) and `clean, misspecified` were `4/4` (`100.0%`, Wilson `[51.0%, 100.0%]`). In the separate D1 calibration studies (`verifier_bootstrap_resamples=200`), `subgroup_detector` clean FP was `0/50 (0.0%, B1b 50-seed; 1/156 = 0.6% B5b grid)`, `noise_detector` clean FP was `0/20 (0.0%, B2 20-seed; 3/156 = 1.9% B5b grid)`, `shift_detector` clean FP was `0/43 (0.0%, Wilson [0.0%, 8.2%])`.
- **Verifier calibration (separate D2 study, not part of the `99`-scenario benchmark; Measured (artifact-backed); `verifier_bootstrap_resamples=200`; `docs/reports/data/calibration_runs/d2_verifier_calibration.json (sha256: 87b140b1bb2894ea62d536eebfe3e9a80d56c4c0e9c5298dff9db1438e81bb4d) + docs/reports/data/calibration_runs/d2_power_vs_vault_size.json (sha256: 558db717207b4f8d60835a9a02e7810e2a103ce932f20632f419e39571f27873)`):** False Accept Rate `0/105` (`0.0%`, Wilson `[0.0%, 3.5%]`), Winner's Curse `0/108` (`0.0%`, Wilson `[0.0%, 3.4%]`), power vs holdout size: `10%` -> noise `10.0%` / subgroup `6.7%`, `20%` -> noise `33.3%` / subgroup `20.0%`, `30%` -> noise `30.0%` / subgroup `6.7%`.
- **Effective benchmark settings:** `repair_isolation="inproc"`, `verifier_bootstrap_resamples=100`, `chooser_max_attempts=3`, `detector_min_group_size=30`, `seed=42`.
- `fixed_playbook_v2`: **not yet run** (not present in this Parquet).
- `synth_credit_tabular_10k` (`>=10,000`-row extra stratum): **not yet run** (opt-in via `scripts/run_benchmark.py --include-10k`).

### Why 25/99

| Cause / Outcome | `fixed_playbook` | `try_everything` | Holdout Gain Range | Class & Root Explanation |
| --- | --- | --- | --- | --- |
| ACCEPTED | 25 | 24 | `[+0.0207, +0.1862]` | Verified & awaiting approval (`shift` 16, `noise` 6, `subgroup` 2, `clean` 1) |
| No failure detected | 25 | 25 | — | **(c)/(d)** `24/30` clean scenarios rightly skipped; `1` materialized failure(s) skipped on full VAL. |
| B2: gain < margin & CI includes 0 | 15 | 18 | `[-0.0476, +0.0058]` | **(b)** Playbook spent budget on sub-optimal repair or **(c)/(d)** model tolerant to mild noise. |
| B4: gain too small & harm > tol | 10 | 10 | `[-0.0357, +0.0182]` | **(c)** Out-of-support feature shift or misspecification unrepairable within harm limit; **(d)** harm guard. |
| B2b: gain >= margin but CI includes 0 | 8 | 8 | `[+0.0110, +0.0562]` | **(c)** `8/8` on small-sample dataset (`synth_credit_tabular`) -> wide bootstrap CIs; **(d)** calibrated CI rule. |
| B3: harm elsewhere > tol | 7 | 7 | `[+0.0123, +0.1532]` | **(b)** Aggressive group weighting harmed non-target groups; **(c)** misspecified linear baseline. |
| A: no VAL improvement | 6 | 6 | — | **(c)/(d)** Mild noise / unrecoverable shift; holdout not read. |
| Critic veto / B2c (< margin) | 3 | 1 | `[+0.0000, +0.0097]` | **(b)** Critic veto on validation before trying later repair or gain just below margin. |

- **Scaling:** Measured at 1k, 10k, 100k rows on one laptop (`1.49 s` (`1k`), `1.76 s` (`10k`), `3.16 s` (`100k`) full-pipeline medians; `3` repeats, warm-up excluded=`True`): wall time stayed within 1.49–3.16 s and process resident memory rose from 382.1 to 727.7 MB (measured in one process, includes earlier runs). Several stages are capped, so this does not show how the system scales beyond 100k.

### Where It Did Not Work / Limitations
1. **Learned chooser vs fixed playbook:** On the `99`-scenario G1 benchmark, `smart` vs `random` was `+0.0074` (`[+0.0009, +0.0139]` — **win**), while `smart` vs `fixed_playbook` was `-0.0053` (`[-0.0098, -0.0009]` — **loss**).
2. **Clean false alarms & model misspecification:** On `clean, misspecified` runs (`n=4`), clean false alarms occurred in `4/4` (`100.0%`, Wilson `[51.0%, 100.0%]`), vs `2/26` (`7.7%`, Wilson `[2.1%, 24.1%]`) on `clean, well-specified` runs (`n=26`).
3. **Subgroup scenarios rarely materialize for boosted models:** Only `13` subgroup scenarios materialized across models: `hist_gbm` (`1/12 = 8.3%`), `lightgbm` (`1/12 = 8.3%`), `xgboost` (`2/12 = 16.7%`), `random_forest` (`3/12 = 25.0%`), `logreg` (`6/7 = 85.7%`).
4. **Quota shortfalls (`6` per `family x model`):** `noise` (`logreg` `5/6`, `random_forest` `5/6`); `shift` (`logreg` `5/6`, `hist_gbm` `5/6`); `subgroup` (`random_forest` `3/6`, `hist_gbm` `1/6`, `xgboost` `2/6`, `lightgbm` `1/6`).
5. **Out-of-support feature shift:** `mean_scale` shifts outside training support cannot be repaired by importance reweighting or thresholds without labeled recent data.
6. **S1-type model misspecification:** Linear `logreg` cannot fit opposite slopes across two subgroups simultaneously within `2.0%` majority-group harm, and ModelMedic has no model-family-switch repair yet.
7. **Small holdout size power (separate D2 study):** At `10%` holdout, Verifier TAR was `6.7%–10.0%` (improving to `20.0%–33.3%` at `20%` holdout).
8. **Setting-sensitive borderline variability:** Borderline policies (random, smart@0.01) varied by +/-1 scenario between reruns of the same seed (random 15 vs 14, smart@0.01 19 vs 18), consistent with n_jobs-sensitive model fitting.
9. **Row-based splits:** Splits are by row, so duplicate or entity-linked records can cross split boundaries; group-aware splitting is planned for Milestone 3.
<!-- RESULTS:END -->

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
   # both verifier reads and benchmark scenario_injector audit entries write to a scoped ledger
   # under data/benchmarks/.work_<size>_s<seed>/vault_ledger.db — standalone inject_data_shift calls
   # without ledger_dir write to DATA_DIR/vault_ledger.db)
   python scripts\run_benchmark.py --size medium --out data\benchmarks --seed 42
   # Scaling curve (1k, 10k, 100k rows)
   python scripts\run_scaling.py --sizes 1000 10000 100000 | Tee-Object -FilePath data\benchmarks\scaling_ps.log
   # Build Markdown/CSV/PNG report and sync README (default: data/benchmarks/benchmark_runs_medium.parquet)
   python scripts\build_report.py --parquet data\benchmarks\benchmark_runs_medium.parquet
   ```
   **Reading logs:** Benchmark and scaling scripts write live progress lines and summaries to `data/benchmarks/benchmark_<size>.log`, `data/benchmarks/scaling.log`, and `data/benchmarks/final_checks.txt` with sensitive strings redacted.

---

## Local API & Demo Endpoints

Local demo mode requires **no authentication** and binds CORS to `http://localhost:5173` and `http://127.0.0.1:5173` by default (`FRONTEND_ORIGIN` overrides). MySQL 8 (`DATABASE_URL`) is required at runtime.

### Running Backend + Frontend Demo UI

```powershell
# Terminal 1: FastAPI backend (port 8000)
uvicorn modelmedic.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React + Vite demo UI (port 5173; proxies /api and /health to http://127.0.0.1:8000 by default)
# Set VITE_API_BASE_URL (e.g. http://127.0.0.1:8000) only to bypass the Vite proxy and call the backend directly.
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` (or `http://localhost:5173`) to use the four cut-line views (**Start Run**, **Live Agent Steps**, **Chat**, **Changes**).

```powershell
# Start the FastAPI server
uvicorn modelmedic.api.main:app --host 127.0.0.1 --port 8000

# 1. List built-in demo scenarios (no file upload needed)
curl.exe -s http://127.0.0.1:8000/api/scenarios

# 2. Queue a run (returns 202 immediately with run_id)
curl.exe -s -X POST http://127.0.0.1:8000/api/runs -H "Content-Type: application/json" -d "{\"scenario_id\":\"demo_noisy_labels\",\"topology\":\"sequential_6\",\"seed\":42}"

# 3. Poll real RunEvents (JSON fallback for SSE GET /api/runs/1/events)
curl.exe -s "http://127.0.0.1:8000/api/runs/1/events/poll?after_seq=0"

# 4. Read summary & Changes, ask grounded Chat, or approve an awaiting_approval run
curl.exe -s http://127.0.0.1:8000/api/runs/1
curl.exe -s -X POST http://127.0.0.1:8000/api/runs/1/chat -H "Content-Type: application/json" -d "{\"question\":\"Why was this repair chosen?\"}"
curl.exe -s -X POST http://127.0.0.1:8000/api/runs/1/approve -H "Content-Type: application/json" -d "{\"reviewer\":\"shiba\",\"notes\":\"Approved\"}"
```

---

## Project Structure

```text
src/modelmedic/
├── config.py        # Runtime/test path helpers
├── types.py         # Frozen Pydantic contracts (Finding, Diagnosis, RepairResult, VerificationResult, PipelineResult)
├── adapters/        # ModelAdapter interface & loaders for sklearn, XGBoost, LightGBM, CatBoost
├── api/             # FastAPI app, /health, real run/SSE/poll, grounded chat, approval & registry routes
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
