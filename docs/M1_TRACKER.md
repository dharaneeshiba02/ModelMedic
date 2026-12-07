# Milestone 1 Tracker
Last updated: 2026-12-07 10:00 IST
Current status: MILESTONE 1 COMPLETE (Groups A–F + Final Checks) — ready for Milestone 2.
Branch: Shiba
Last commit: (pending Group F & M1 Final commit)

### Cross-milestone maintenance — M2 audit follow-up (2026-12-07)
- [x] Pipeline idempotency now fingerprints fitted adapter state, runtime decision settings, and seed.
- [x] Vault scenario-transform callbacks receive feature columns only; labels and row IDs remain internal to `splits.py`.
- [x] DuckDB path literals escape single quotes; regression coverage uses a quoted directory.

### Cross-milestone maintenance — benchmark ledger isolation
- [x] Updated the shared `VaultAccess` default path to accept the effective settings data directory; no M1 vault guard was weakened.
- [x] Added regression coverage for a fresh benchmark rerun after changing `n_jobs`.
- [x] Verified test default ledgers use per-test temporary `DATA_DIR`; no test targets the real `data/vault_ledger.db`.

---

## To-do list

### Environment
- [x] ENV0. Create .venv (Python 3.12.10), install deps, write pyproject.toml and README.md

### Group A — Data Layer (src/modelmedic/)
- [x] A1. `types.py` — shared frozen/pydantic types: `SplitName`, `SplitInfo`, `DatasetBundle`, and any shared schemas the adapters and injectors need
- [x] A2. `data/settings_loader.py` — load app-level config from .env/file: `random_seed`, `n_jobs`, `memory_limit_mb`, `data_dir`, `mlflow_uri`, `db_url`; fail clearly on missing values, never log secrets
- [x] A3. `data/io.py` — load CSV/Parquet lazily (Polars/DuckDB), convert CSV→Parquet once, validate target col, check class count ≥ 2, deduplicate columns, missing-value report; must work above-RAM
- [x] A4. `data/splits.py` — `create_four_way_split`: stratified, seeded, deterministic, default 60/15/10/15; persists row-id Parquet index files + manifest with seed/ratios/content hash; `VaultAccess` token (only Verifier gets one), `VaultAlreadyUsedError` on second vault read; leakage check (four row-id sets disjoint, cover all rows)
- [x] A5. `data/sampler.py` — `sample_split` (stratified, respects rare subgroups) and `iter_split_chunks` (generator, big-data safe); both refuse VAULT without a `VaultAccess` token

### Group B — Model Adapters (src/modelmedic/adapters/)
- [x] B6. `adapters/base.py` — `ModelAdapter` ABC with `AdapterLevel` (BLACK_BOX / REFITTABLE), `ModelMetadata` Pydantic model, abstract `predict/predict_proba`, optional `clone_unfitted/fit/save`; `BLACK_BOX` raises `NotImplementedError` on `fit`
- [x] B7. `adapters/loader.py` + four family adapters (`sklearn_adapter.py`, `xgboost_adapter.py`, `lightgbm_adapter.py`, `catboost_adapter.py`) — detect family from file extension + class; pickle security warning in docstring and log; wrap raw `xgboost.Booster` to accept DataFrame; `load_model_adapter(path, task_type, preprocessor_path, trusted_source)` function
- [x] B8. `tests/test_adapters.py` — contract tests per family (sklearn, XGBoost sklearn+native .json+Booster, LightGBM sklearn+.txt, CatBoost sklearn+.cbm); version-mismatch warning test; BLACK_BOX raises NotImplementedError on fit; all tests use tiny models trained inside the test

### Group C — Failure Injectors (src/modelmedic/injectors/)
- [x] C9. `injectors/base.py` + `subgroup_drop.py` + `noisy_labels.py` + `data_shift.py` — each returns `InjectionResult(manifest, ground_truth)`; ground-truth records failure_type, severity, affected groups/cols/rate; may only modify splits PLAN.md permits, NEVER touch vault; seeded and deterministic
- [x] C10. `tests/test_injectors.py` — test each injector degrades the target metric proportionally to severity; vault-untouched assertion; determinism check

### Group D — Baseline Trainer (src/modelmedic/baseline/trainer.py)
- [x] D11. `baseline/trainer.py` — train logistic regression + gradient boosting on TRAIN, evaluate on VALIDATION only, log params/metrics/model to MLflow (local file store), save with joblib; report accuracy, macro-F1, per-class recall; never touch VAULT or TEST

### Group E — Database Skeleton (src/modelmedic/db/)
- [x] E12. `db/engine.py` + `db/models.py` + `db/repository.py` + Alembic migration `0001_initial_schema.py` — SQLAlchemy 2.x ORM matching the DDL in PLAN.md §4; MySQL 8 target, SQLite fallback for tests; `Repository` class with all methods from PLAN.md §2 Step 3; tests run on SQLite, no MySQL required

### Group F — API Skeleton (src/modelmedic/api/)
- [x] F13. `api/main.py` + `routes_runs.py` + `routes_analysis.py` + `routes_chooser.py` + `routes_chat.py` + `routes_registry.py` — `/health`, M1 route stubs from PLAN.md §5; SSE plumbing with typed event schema; events emitted ONLY by real backend work, never fake; tests with FastAPI TestClient

### Final Checks
- [x] FIN. `pytest -q` all pass; `ruff check .` clean; update `docs/PROGRESS.md` and `docs/DECISIONS.md`

---

## Task log (newest first)

### F13 & FIN - API Skeleton, SSE Plumbing, and Milestone 1 Sign-off - DONE
- What I did: Built FastAPI backend (`api/main.py`, `api/event_bus.py`, `routes_runs.py`, `routes_analysis.py`, `routes_chooser.py`, `routes_chat.py`, `routes_registry.py`) with `/health`, 501 M1 stubs, real-event `EventBus` persisting to `steps` and supporting `Last-Event-ID` SSE reconnect replay, local-only CORS (`frontend_origin`), and zero pickle/VAULT exposure. Updated `.env.example` with all `AppSettings` keys, added `api_host`/`api_port`/`frontend_origin` to `settings_loader.py`, and ran the full `pytest -q` suite (including both 1M-row `@pytest.mark.slow` tests).
- Summary of Milestone 1:
  - **What exists:** Python 3.12.10 environment; frozen Pydantic `types.py`; `settings_loader.py` with secret redaction; lazy Polars/DuckDB `io.py`; deterministic 4-way `splits.py` with persistent atomic `VaultAccess` SQLite ledger, manifest tamper detection, `PublicSplitManifest`, and static source guard; `sampler.py`; `ModelAdapter` + 4 family adapters (`sklearn`, `xgboost`, `lightgbm`, `catboost`); 3 core injectors (`subgroup_drop`, `noisy_labels`, `data_shift` per `D-M1-03 revised`); `baseline/trainer.py` with MLflow local file store; SQLAlchemy 2.x + Alembic `0001_initial_schema.py` (10 tables); FastAPI `/health`, 501 stubs, and real-event SSE.
  - **What is deferred:** Live MySQL 8 server execution (tested via SQLite; `@pytest.mark.mysql` test ready when `MYSQL_TEST_URL` is set) and migrating the `VaultAccess` ledger from `DATA_DIR/vault_ledger.db` into the MySQL DB; detectors, diagnostics, repairs, verifier, chooser, LLM client, LangGraph agents, and React UI (Milestones 2+).
  - **Decisions:** `D-M1-01` (configurable `n_jobs`), `D-M1-02` (baseline trainer in M1), `D-M1-03 revised` (injector split scope), `D-M1-04` (`trust_pickle=False` & M1 classification-only adapters), `D-M1-05` (`VaultAccess`/`PublicSplitManifest` software guard), `D-M1-06` (MLflow local file store + SQLite fallback).
- Files created or changed: `src/modelmedic/api/*`, `src/modelmedic/data/settings_loader.py`, `.env.example`, `README.md`, `tests/test_api_sse.py`, `docs/M1_TRACKER.md`, `docs/PROGRESS.md`
- Tests run and result: `pytest -q` (full suite incl. slow) -> 93 passed, 1 skipped (`@pytest.mark.mysql`); `ruff check .` -> All checks passed!
- Why it matters for the project: Completes Milestone 1 end-to-end with verified data isolation, multi-family model loading, failure injection, baseline tracking, DB migrations, and real-event SSE streaming.
- Commit: pending Group F & M1 Final commit

### E12 - Database Skeleton & Alembic Migration (db/, alembic/) - DONE
- What I did: Removed `n_jobs` from `LogisticRegression` in `baseline/trainer.py` (eliminating all 5 sklearn deprecation warnings) and recorded `D-M1-06` (MLflow local file store + SQLite fallback) in `docs/DECISIONS.md`. Built SQLAlchemy 2.x models for all 10 tables in `PLAN.md` §4 (`datasets`, `models`, `scenarios`, `runs`, `steps`, `benchmark_results`, `chooser_versions`, `chat_messages`, `approvals`, `audit_log`), portable across MySQL 8 and SQLite (`PRAGMA foreign_keys=ON`), `get_engine` / `get_session` reading `db_url` via `settings_loader`, `Repository` with M1 CRUD + append-only `audit_log`, and Alembic `0001_initial_schema.py`. Kept `VaultAccess` ledger in `DATA_DIR/vault_ledger.db` for M1 (can migrate to DB later).
- Files created or changed: `src/modelmedic/baseline/trainer.py`, `docs/DECISIONS.md`, `pyproject.toml`, `alembic.ini`, `alembic/env.py`, `alembic/script.py.mako`, `alembic/versions/0001_initial_schema.py`, `src/modelmedic/db/__init__.py`, `src/modelmedic/db/engine.py`, `src/modelmedic/db/models.py`, `src/modelmedic/db/repository.py`, `tests/test_db.py`, `docs/M1_TRACKER.md`, `docs/PROGRESS.md`
- Tests run and result: `pytest -q -m "not slow"` -> 70 passed, 1 skipped (`@pytest.mark.mysql`), 2 deselected, 0 deprecation warnings; `ruff check .` -> All checks passed!
- Why it matters for the project: Gives ModelMedic a versioned, MySQL 8-ready relational schema with SQLite testability and an append-only audit trail.
- Commit: pending Group E commit

### D11 - Baseline Trainer & Idempotent Scenario Build (baseline/trainer.py, splits.py) - DONE
- What I did: Split `VaultAccess` persistence into `vault_reads` (single-use verification) and `vault_audit_log` (append-only for all reads/builds), making `scenario_build:` idempotent while keeping Verifier reads strictly single-use. Implemented `src/modelmedic/baseline/trainer.py` (`train_baseline`) training `LogisticRegression` and `HistGradientBoostingClassifier` pipelines on `TRAIN` and evaluating on `VALIDATION` only (supporting both clean splits and injector overrides, sampling via `data/sampler`, respecting `n_jobs` and `memory_limit_mb`, saving `.joblib` models, and logging params/metrics/artifacts to local MLflow file store with `MLFLOW_ALLOW_FILE_STORE=true`).
- Files created or changed: `src/modelmedic/data/splits.py`, `tests/test_injectors.py`, `src/modelmedic/baseline/__init__.py`, `src/modelmedic/baseline/trainer.py`, `tests/test_baseline_trainer.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest -q -m "not slow"` -> 67 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Establishes deterministic "before repair" baselines on clean and corrupted scenarios without ever touching VAULT or TEST.
- Commit: pending Group D commit

### C-CHECK - Group C Vault Isolation & Immutability Audit - DONE
- What I did: Removed `VaultAccess` completely from `injectors/data_shift.py` and moved the internal `VaultAccess(verifier_id="scenario_injector")` call inside `splits.py::apply_vault_feature_transform` using `run_id=f"scenario_build:{scenario_id}"` and `purpose="data_shift_injection"`, so scenario builds never consume the Verifier's single verification read and injector code never sees vault rows. Added tests verifying subsequent Verifier read succeeds, original manifest `content_hash` stays valid after all 3 injectors, `shift_spec` is invariant to VAULT row changes, and `VaultAccess` does not appear in `src/modelmedic/injectors/`.
- Files created or changed: `src/modelmedic/data/splits.py`, `src/modelmedic/injectors/data_shift.py`, `tests/test_injectors.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest -q -m "not slow"` -> 63 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Guarantees strict separation between scenario construction and Verifier evaluation while proving injectors never alter original splits or read VAULT to choose parameters.
- Commit: pending C-CHECK commit

### C9 & C10 - Failure Injectors and Tests (injectors/) - DONE
- What I did: Implemented `injectors/base.py`, `subgroup_drop.py` (TRAIN only), `noisy_labels.py` (TRAIN only), and `data_shift.py` (TRAIN clean; identical TRAIN-derived affine shift spec applied to VALIDATION, TEST, and VAULT via `apply_vault_feature_transform` + `VaultAccess`, labels unchanged) per `D-M1-03 (revised)`. Added `tests/test_injectors.py` verifying determinism, ground truth, monotonic subgroup drop, untouched splits, identical shift spec across VAL/VAULT/TEST, and static source guard compliance.
- Files created or changed: `src/modelmedic/data/splits.py`, `src/modelmedic/injectors/__init__.py`, `src/modelmedic/injectors/base.py`, `src/modelmedic/injectors/subgroup_drop.py`, `src/modelmedic/injectors/noisy_labels.py`, `src/modelmedic/injectors/data_shift.py`, `tests/test_injectors.py`, `docs/M1_TRACKER.md`, `docs/PROGRESS.md`
- Tests run and result: `pytest -q -m "not slow"` -> 60 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Provides reproducible, ground-truthed failure scenarios for benchmark evaluation without ever leaking VAULT rows into parameter selection.
- Commit: pending Group C commit

### A-HARDEN - Hardening data/splits.py (VaultAccess ledger, manifest hash, determinism, guard) - DONE
- What I did:
  1. Replaced in-memory `VaultAccess` set with a persistent SQLite ledger under `DATA_DIR/vault_ledger.db`, guarded by a per-path `threading.Lock` + SQLite `BEGIN IMMEDIATE` transaction so separate instances and racing threads cannot bypass single-read-per-run.
  2. Added `ManifestTamperedError` and `_compute_manifest_hash` (incorporating Parquet size + SHA-256 and all 4 sorted index files) verified in `load_split_manifest`.
  3. Added `np.sort(row_ids)` before `rng.shuffle(row_ids)` in `create_four_way_split` so splits are invariant to input Parquet row order.
  4. Added `PublicSplitManifest` + `to_public_manifest` omitting `vault_idx_path`, moved VAULT gate into `authorize_split_access` in `splits.py`, added a static source guard test scanning `src/modelmedic/`, and documented the software-guard scope in `splits.py` and `docs/DECISIONS.md` (`D-M1-05`).
  5. Rejected null target values with `DataValidationError` and computed the exact minimum rows per class for `TinyClassError` (`6` for `60/15/10/15`).
  6. Added `tests/conftest.py` (`DATA_DIR` per-test isolation) and 7 tests in `tests/test_splits_harden.py`.
- Files created or changed: `src/modelmedic/data/splits.py`, `src/modelmedic/data/sampler.py`, `src/modelmedic/types.py`, `tests/conftest.py`, `tests/test_splits_harden.py`, `docs/DECISIONS.md`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest -q -m "not slow"` -> 57 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Makes VAULT single-read enforcement persistent and thread-safe, detects index/data tampering, and prevents accidental VAULT references outside `splits.py`/`verifier/`.
- Commit: pending A-HARDEN commit

### B-FIX - Pyrefly diagnostics in xgboost_adapter.py & lightgbm_adapter.py - DONE
- What I did: Added explicit `None` check on `obj.get_booster().feature_names` in `xgboost_adapter.py`, updated `XGBoostBoosterAdapter.predict_proba` to pass numpy arrays to `DMatrix` when `feature_names` is `None`, removed 4 genuinely redundant `int()`/`str()` casts (`xgboost_adapter.py` line 113; `lightgbm_adapter.py` lines 112, 145, 172), kept numpy-scalar-safe conversion via `_to_python_int()` for `n_features_in_` / `n_features_`, and added `test_xgb_raw_booster_numpy_no_feature_names`.
- Files created or changed: `src/modelmedic/adapters/xgboost_adapter.py`, `src/modelmedic/adapters/lightgbm_adapter.py`, `tests/test_adapters_xgboost.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest -q -m "not slow"` -> 50 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Ensures raw numpy-trained Boosters work cleanly without feature names and keeps static type checks free of `None` errors without `# type: ignore`.
- Commit: pending B-FIX commit

### B8 - Comprehensive adapter contract & security tests - DONE
- What I did: Added `tests/test_adapters_contract.py` testing all 7 model variants (`LogisticRegression`, `Pipeline`, `XGBClassifier`, raw `XGBoost Booster`, `LightGBM Booster`, `LGBMClassifier`, `CatBoostClassifier`) across both binary and 3-class datasets, plus `UnsafeModelFileError`, `trust_pickle=True` logging, `ModelLoadError` on corrupt/truncated/URL/missing/oversized files, `UnsupportedModelError` on unknown extensions/regressors, and `AdapterInputError` on bad column counts/names.
- Files created or changed: `tests/test_adapters_contract.py`, `docs/M1_TRACKER.md`, `docs/PROGRESS.md`
- Tests run and result: `pytest -q -m "not slow"` -> 49 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Guarantees every adapter family obeys the exact `predict_proba`, `classes_`, non-mutation, and pickle-safety contracts before injectors and trainers build on top of them.
- Commit: pending B8 commit

### B7 - Loader and 4 family adapters (adapters/) - DONE
- What I did: Implemented `load_model_adapter(path, *, trust_pickle=False, max_model_file_mb=None)` in `adapters/loader.py` and the 4 family adapters (`sklearn_adapter.py`, `xgboost_adapter.py`, `lightgbm_adapter.py`, `catboost_adapter.py`) with URL/missing/size-cap/pickle-safety checks, SHA-256 logging, corrupt-file `ModelLoadError` wrapping, and regressor rejection.
- Files created or changed: `src/modelmedic/adapters/loader.py`, `src/modelmedic/adapters/sklearn_adapter.py`, `src/modelmedic/adapters/xgboost_adapter.py`, `src/modelmedic/adapters/lightgbm_adapter.py`, `src/modelmedic/adapters/catboost_adapter.py`, `tests/test_adapters_sklearn.py`, `tests/test_adapters_xgboost.py`, `tests/test_adapters_lightgbm.py`, `tests/test_adapters_catboost.py`, `docs/M1_TRACKER.md`
- Tests run and result: `test_adapters_sklearn.py` (2 passed), `test_adapters_xgboost.py` (7 passed), `test_adapters_lightgbm.py` (3 passed), `test_adapters_catboost.py` (3 passed).
- Why it matters for the project: Allows ModelMedic to load and refit (or predict on) models across all 4 tabular ML families safely and uniformly.
- Commit: pending B7 commit

### B6 - ModelAdapter base class (adapters/base.py) - DONE
- What I did: Implemented `ModelAdapter` ABC in `src/modelmedic/adapters/base.py` with `AdapterLevel` (`BLACK_BOX`/`REFITTABLE`), `classes_`, `n_features`, `feature_names`, `_validate_input` (`AdapterInputError`), `_normalize_proba` (always `(n_rows, n_classes)` summing to 1), and `AdapterCapabilityError` on `fit`/`clone_unfitted` for `BLACK_BOX`. Extended `ModelMetadata` in `types.py` (`source_path`, `file_hash`, `library_version`) and added `max_model_file_mb` (default 500 MB) to `settings_loader.py`.
- Files created or changed: `src/modelmedic/adapters/__init__.py`, `src/modelmedic/adapters/base.py`, `src/modelmedic/types.py`, `src/modelmedic/data/settings_loader.py`, `tests/test_adapters_base.py`, `pyproject.toml`, `docs/DECISIONS.md`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest -q -m "not slow"` -> 19 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Gives all 4 ML family adapters a uniform, non-mutating prediction/refit contract and consistent probability shapes.
- Commit: pending B6 commit

### TOOL0 - Graphify and Ponytail tooling setup - DONE
- What I did: Installed `uv==0.13.10` and `graphifyy==0.9.124`, ran `graphify antigravity install`, added `graphify-out/` to `.gitignore`, built the initial graph for `src/`, `tests/`, `docs/` (296 nodes, 559 edges, 20 communities), installed `ponytail==5.3.3` (`ebd8654`) into `.agents/plugins/ponytail/` (without `.git`), and merged the Ponytail section into `AGENTS.md` with explicit project precedence rules.
- Files created or changed: `AGENTS.md`, `.gitignore`, `.agents/rules/graphify.md`, `.agents/workflows/graphify.md`, `.agents/plugins/ponytail/`, `docs/M1_TRACKER.md`
- Tests run and result: `graphify update .` succeeded (24 files extracted).
- Why it matters for the project: Gives every session AST-based architecture navigation (`graphify`) and concise coding discipline (`ponytail`).
- Commit: pending "Add graphify and ponytail tooling"

### A-FIX - Pyrefly & Ruff static check fixes - DONE
- What I did: Added explicit `None` checks with clear error messages after DuckDB `fetchone()` calls in `data/io.py` and `data/splits.py`, removed the unnecessary `int(round(...))` in `data/sampler.py`, switched string enums in `types.py` to `StrEnum` for Python 3.12/Ruff `UP042`, and added unit tests for the new `None` error paths.
- Files created or changed: `src/modelmedic/data/io.py`, `src/modelmedic/data/splits.py`, `src/modelmedic/data/sampler.py`, `src/modelmedic/types.py`, `tests/test_io.py`, `tests/test_data_splits.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest -q -m "not slow"` -> 17 passed, 2 deselected; `ruff check .` -> All checks passed!
- Why it matters for the project: Eliminates silent `None` subscript/unpacking crashes on empty DuckDB results and keeps static analysis clean without `# type: ignore`.
- Commit: pending A-FIX commit

### A5 - Stratified sampler and chunk iterator (data/sampler.py) - DONE
- What I did: Implemented `sample_split` (stratified with rare-subgroup minimum count and deterministic row sorting) and `iter_split_chunks` (streaming Polars generator), both enforcing `VaultAccess` for VAULT reads.
- Files created or changed: `src/modelmedic/data/sampler.py`, `tests/test_sampler.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest tests/test_sampler.py` -> 3 passed, 0 failed (including 1M-row chunked iteration test); full fast suite -> 15 passed, 2 slow deselected.
- Why it matters for the project: Enables diagnostics and repairs to sample rare subgroups deterministically and detectors to scan millions of rows in chunks without ever touching VAULT without a token.
- Commit: pending A5 commit

### A4 - 4-way splits and VaultAccess (data/splits.py) - DONE
- What I did: Implemented `create_four_way_split` (stratified, deterministic, 60/15/10/15 default), `VaultAccess` single-use-per-run capability token with audit logging and `VaultAlreadyUsedError`, `load_split_lazy`, and DuckDB `verify_split_integrity`.
- Files created or changed: `src/modelmedic/data/splits.py`, `tests/test_data_splits.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest tests/test_data_splits.py` -> 4 passed, 0 failed (including 1M-row split test).
- Why it matters for the project: Guarantees VAULT rows are disjoint from train/validation/test and can only be read once per run by the Verifier.
- Commit: pending A4 commit

### A3 - Lazy IO and Validation (data/io.py) - DONE
- What I did: Implemented `ingest_to_parquet`, `open_dataset`, and `validate_dataset` using Polars streaming and DuckDB so CSVs convert to Parquet once with `_mm_row_id` and validate target column, class count >= 2, duplicate headers, and missing values out-of-core.
- Files created or changed: `src/modelmedic/data/io.py`, `tests/test_io.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest tests/test_io.py` -> 3 passed, 0 failed.
- Why it matters for the project: Allows ModelMedic to ingest and validate datasets larger than RAM without loading the full file into memory.
- Commit: pending A3 commit

### A2 - Settings loader (data/settings_loader.py) - DONE
- What I did: Implemented `AppSettings` (`pydantic-settings`) and `load_app_settings` / `load_dataset_settings` with `SecretStr` redaction (`safe_summary()`), dynamic `n_jobs` default (`max(1, cpu_count - 1)`), and clear `SettingsError` on missing values.
- Files created or changed: `src/modelmedic/data/__init__.py`, `src/modelmedic/data/settings_loader.py`, `tests/test_settings_loader.py`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest tests/test_settings_loader.py` -> 3 passed, 0 failed.
- Why it matters for the project: Centralizes configuration without hardcoded hardware assumptions and prevents database passwords or API keys from leaking into logs.
- Commit: pending A2 commit

### A1 - Shared types (types.py) - DONE
- What I did: Created `src/modelmedic/__init__.py` and `src/modelmedic/types.py` with frozen Pydantic schemas (`SplitName`, `SplitInfo`, `DatasetBundle`, `SplitManifest`, `DatasetSettings`, `ModelMetadata`, `InjectionResult`, `RunEvent`) and added `pythonpath = ["src"]` to `pyproject.toml`.
- Files created or changed: `src/modelmedic/__init__.py`, `src/modelmedic/types.py`, `tests/test_types.py`, `pyproject.toml`, `docs/M1_TRACKER.md`
- Tests run and result: `pytest tests/test_types.py` -> 4 passed, 0 failed.
- Why it matters for the project: Gives every module immutable, strongly typed contracts for splits, adapters, injectors, and SSE events.
- Commit: pending A1 commit

### ENV0 - Environment setup - DONE
- What I did: Created `.venv` with Python 3.12.10, installed all required data, ML, DB, API, and test dependencies (`polars==2.2.0`, `duckdb==2.0.1`, `pandas==3.1.1`, `pyarrow==26.0.1`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `joblib==1.6.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.3`, `mlflow==3.18.0`, `sqlalchemy==2.1.9`, `alembic==1.20.1`, `pymysql==1.2.4`, `fastapi==0.165.0`, `uvicorn==0.55.0`, `httpx==0.29.0`, `python-dotenv==1.2.4`, `pytest==9.2.0`, `ruff==0.17.6`), and wrote `pyproject.toml`, `.env.example`, and `README.md`.
- Files created or changed: `pyproject.toml`, `README.md`, `.env.example`, `docs/M1_TRACKER.md`, `AGENTS.md`, `docs/DECISIONS.md`
- Tests run and result: `pip check` passed ("No broken requirements found"); import test verified by user.
- Why it matters for the project: Gives every module a reproducible Python 3.12 environment with all ML, database, and API libraries ready.
- Commit: pending ENV0 commit

---

## Failures and blockers

_None yet._

---

## Decisions and deviations

- **D-M1-01** (2026-11-30): `n_jobs` is NOT hardcoded to 2. `settings_loader.py` reads it from config (default: `max(1, cpu_count - 1)`). Rule `n_jobs <= 2` in PLAN.md was written for dev-laptop context; the setting makes this configurable without baking in an assumption. Dev/CI can set `N_JOBS=1` in their `.env`.
- **D-M1-02** (2026-11-30): Baseline trainer (D11) is not in PLAN.md's original module list but is added per the user request (Milestone 1, Step 2 D). Noted here so it stays in scope.
- **D-M1-03 (revised 2026-11-30):** Injector scope rules (user-confirmed):
  - `inject_data_shift`: TRAIN stays clean and is used only to compute the shift spec (column selection, magnitude, direction). VALIDATION, VAULT, and TEST all receive the **same** seeded shift spec. Labels are never changed.
  - `inject_noisy_labels` and `inject_subgroup_drop`: modify TRAIN only. VALIDATION, VAULT, and TEST stay completely clean (no changes to features or labels).
  - Vault rows are never read to choose injection parameters for any injector.
  - Tests must assert: (a) the shift spec is identical across val/vault/test; (b) TRAIN features are unchanged by `inject_data_shift`; (c) no injector changes vault labels; (d) vault rows were not accessed when choosing parameters.

---

## Pre-merge checks (2026-12-01)

| Check | Result | Details |
|---|---|---|
| **1. Type Check (`pyrefly` + `ruff`)** | **PASS** | `pyrefly check src tests` -> `0 errors` (0 warnings, 1 suppressed); `ruff check .` -> `All checks passed!`; `pytest -q` -> `93 passed, 1 skipped` (with `PYTHONPATH=""`). |
| **2. Clean Clone Test (`ModelMedic-test`)** | **PASS** | Cloned `Shiba` fresh, created Python 3.12 `.venv`, `pip install -e ".[dev]"` succeeded (`setuptools.build_meta`), `pytest -q` -> `93 passed, 1 skipped` (`PYTHONPATH=""`), `import modelmedic` OK, `alembic upgrade head` OK, `uvicorn /health` -> `200 OK`. |
| **3. File Hygiene & Secrets** | **PASS** | `git status` clean; `git ls-files` has zero `.env`, `.venv/`, `data/`, `mlruns/`, `graphify-out/`, `*.pkl`, `*.joblib`, `*.parquet`, `*.db`; `git grep` found 0 real secrets. |
| **4. Clean Up** | **PASS** | `D:\Project Phase II\ModelMedic-test` deleted (`Test-Path` = `False`). |

**PR Readiness:** Safe to open pull request (`Shiba` -> `main`).

---

## How to resume

**Next task:** Milestone 2 — `detectors/` (`subgroup_detector.py`, `noise_detector.py`, `shift_detector.py`).
**Half-done:** None (Milestone 1 complete; live MySQL run and DB-backed `VaultAccess` ledger deferred to later milestones).
**Command to run first after resuming:** `.venv\Scripts\python.exe -m pytest -q -m "not slow"`
**Key context:** All Milestone 1 groups (ENV0, A–F) are complete and tested (93 passed incl. 1M-row slow tests, 1 skipped MySQL test). **Reminder:** run `graphify update .` after finishing each group.
