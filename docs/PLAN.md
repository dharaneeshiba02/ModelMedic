# RECLAIM / ModelMedic — Implementation Plan

> **Research Title:** RECLAIM — *Reasoning Engine for Continuous Learning, Analysis and Intelligent Model Repair*
> **Product / UI Name:** ModelMedic
> **Continuous Learning Definition:** In RECLAIM, *continuous learning* refers strictly to the **Smart Chooser** contextual bandit retraining/updating its repair-selection policy from logged past runs in the MySQL case log. Repaired ML models are **never** updated online.

---

## 1. Final Folder Structure

```text
ModelMedic/
├── AGENTS.md
├── .env.example                     # DB URL, LLM provider & keys, n_jobs, MLflow URI
├── pyproject.toml                   # Python 3.11+ deps, pytest, mypy, ruff
├── Dockerfile                       # Optional containerization (not required locally)
├── docker-compose.yml               # Optional MySQL 8 + API + Frontend
├── alembic.ini
├── alembic/
│   ├── env.py
│   └── versions/                    # Alembic migrations for MySQL 8
├── .agents/rules/
│   ├── project-context.md
│   ├── llm-rules.md
│   ├── python-style.md
│   └── react-style.md
├── docs/
│   ├── CONTEXT.md
│   ├── PROGRESS.md
│   ├── DECISIONS.md
│   └── PLAN.md
├── src/modelmedic/
│   ├── __init__.py
│   ├── config.py                    # Settings from .env (DB, LLM, n_jobs<=2, caps)
│   ├── types.py                     # Shared Pydantic/dataclass schemas & enums
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── base.py                  # ModelAdapter ABC (black_box | refittable)
│   │   ├── loader.py                # Safe loader, version check, pickle warning
│   │   ├── sklearn_adapter.py
│   │   ├── xgboost_adapter.py       # sklearn API + native .json/.ubj + Booster wrapper
│   │   ├── lightgbm_adapter.py      # sklearn API + native .txt
│   │   └── catboost_adapter.py      # sklearn API + native .cbm
│   ├── data/
│   │   ├── __init__.py
│   │   ├── io.py                    # CSV/Parquet -> Parquet + DuckDB/Polars lazy reader
│   │   ├── splits.py                # Deterministic 4-way split (train/val/VAULT/test)
│   │   ├── sampler.py               # Stratified & chunked sampling for scale (10k–10M)
│   │   └── settings_loader.py       # Target, sensitive cols, task_type validator
│   ├── db/
│   │   ├── __init__.py
│   │   ├── engine.py                # SQLAlchemy 2.x pooled engine (MySQL 8 / SQLite dev)
│   │   ├── models.py                # ORM models matching MySQL DDL
│   │   └── repository.py            # CRUD, batched benchmark inserts, chooser queries
│   ├── injectors/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── subgroup_drop.py
│   │   ├── noisy_labels.py
│   │   └── data_shift.py
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── subgroup_detector.py     # Chunked per-group metrics
│   │   ├── noise_detector.py        # Out-of-fold disagreement / loss outliers
│   │   └── shift_detector.py        # Chunked PSI / KS drift
│   ├── diagnostics/
│   │   ├── __init__.py
│   │   ├── fairlearn_diag.py        # Subgroup disparity on stratified sample
│   │   ├── shap_diag.py             # Top shifted/biased features via SHAP sample
│   │   └── evidently_diag.py        # Covariate/prediction drift report summary
│   ├── repairs/
│   │   ├── __init__.py
│   │   ├── registry.py              # Fixed, tested repair whitelist
│   │   ├── subgroup_repairs.py      # Reweighting, targeted oversampling, group thresholds
│   │   ├── noise_repairs.py         # Drop suspicious labels, soft labels, robust training
│   │   └── shift_repairs.py         # Importance weighting, retrain recent, drop unstable
│   ├── verifier/
│   │   ├── __init__.py
│   │   ├── evaluator.py             # Plain-code VAULT check, harm<=2pt, multi-seed, rollback
│   │   ├── critic.py                # Deterministic sanity/leakage/regression critic
│   │   └── stop_rules.py            # Target met, plateau (2-3 steps), hidden time cap
│   ├── chooser/
│   │   ├── __init__.py
│   │   ├── bandit.py                # LinUCB / Thompson Sampling contextual bandit
│   │   ├── reward.py                # gain - harm_elsewhere - time_cost
│   │   ├── baselines.py             # random, try_everything, fixed_playbook, llm_only
│   │   └── offline_eval.py          # Leave-one-dataset-out & leave-one-family-out
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── client.py                # Single provider switch + retry-once + template fallback
│   │   ├── grounding.py             # Evidence-block builder from MySQL logs
│   │   └── number_checker.py        # Deterministic regex/float verifier against logs
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── state.py                 # LangGraph TypedDict state
│   │   ├── nodes.py                 # Inspector, Investigator, Strategist, Fixer, Verifier, Chat
│   │   ├── graph.py                 # Sequential + parallel-specialist/trial topologies
│   │   └── events.py                # Real-time event emitter (DB + SSE queue)
│   ├── benchmark/
│   │   ├── __init__.py
│   │   ├── datasets.py              # 10–20 OpenML/UCI/sklearn loaders + row caps
│   │   ├── runner.py                # Chunked, resumable scenario x action grid runner
│   │   └── scaling.py               # Runtime & peak RSS memory profiler (10k–10M rows)
│   └── api/
│       ├── __init__.py
│       ├── main.py                  # FastAPI app, CORS, lifespan
│       ├── routes_runs.py           # Start, status, SSE stream, replay, history, approvals
│       ├── routes_analysis.py       # Detectors, diagnostics, repairs, group comparison
│       ├── routes_chooser.py        # Chooser compare, benchmark explorer, scaling curves
│       ├── routes_chat.py           # Grounded chat endpoint
│       └── routes_registry.py       # Models/adapters registry & LLM settings
├── tests/
│   ├── conftest.py                  # SQLite/MySQL test DB, fake LLM, synthetic fixtures
│   ├── test_adapters.py
│   ├── test_data_splits.py          # Includes strict VAULT leakage tests
│   ├── test_db.py
│   ├── test_injectors.py
│   ├── test_detectors.py
│   ├── test_diagnostics.py
│   ├── test_repairs.py
│   ├── test_verifier.py
│   ├── test_chooser.py
│   ├── test_llm_grounding.py
│   ├── test_agents.py
│   ├── test_scaling.py
│   ├── test_api_sse.py              # Verifies every UI progress element maps to a real event
│   └── test_e2e.py
└── frontend/
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── api/client.ts            # Typed REST + SSE (with polling fallback) client
        ├── types/events.ts          # Shared event & API types
        ├── components/              # Shared Layout, RealProgressBar, StatusBadge, Charts
        └── pages/                   # 15 views mapped in Section 5
```

---

## 2. Module-by-Module Build Order

Build in strict dependency order. Work on one module at a time and pass its tests before moving on.

### Step 1: `adapters/` (ModelAdapter Interface & Family Loaders)
- **Purpose:** Unify predictions, cloning, sample-weighted refitting, and preprocessing across sklearn, XGBoost, LightGBM, and CatBoost.
- **Public Signatures:**
  ```python
  class AdapterLevel(str, Enum):
      BLACK_BOX = "black_box"
      REFITTABLE = "refittable"

  class ModelMetadata(BaseModel):
      model_family: Literal["sklearn", "xgboost", "lightgbm", "catboost", "mlp", "onnx"]
      adapter_level: AdapterLevel
      task_type: Literal["classification", "regression"]
      library_versions: dict[str, str]
      version_warnings: list[str]
      feature_names: list[str] | None

  class ModelAdapter(ABC):
      metadata: ModelMetadata
      @abstractmethod
      def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray: ...
      def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray: ...
      def clone_unfitted(self) -> "ModelAdapter": ...
      def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "ModelAdapter": ...
      def save(self, path: Path) -> None: ...

  def load_model_adapter(
      model_path: Path,
      task_type: Literal["classification", "regression"],
      preprocessor_path: Path | None = None,
      trusted_source: bool = False,
  ) -> ModelAdapter: ...
  ```
- **Notes:** `load_model_adapter` emits an explicit security warning for `.pkl`/`.joblib` unless `trusted_source=True`, checks recorded vs installed library versions, wraps raw `xgboost.Booster` to accept DataFrames via `DMatrix`, and applies `preprocessor_path` automatically if preprocessing is external.
- **Dependencies:** `types.py`, `config.py`.
- **Acceptance Tests:** Contract tests per family (sklearn, XGBoost sklearn+native+Booster, LightGBM sklearn+native, CatBoost sklearn+native); version mismatch warning test; `BLACK_BOX` raises `NotImplementedError` on `fit`.

### Step 2: `data/` (Parquet + DuckDB/Polars Layer & 4-Way Splits)
- **Purpose:** Handle 10k–10M row datasets out-of-core via Parquet + DuckDB/Polars, enforce deterministic 4-way splits (`train / validation / VAULT / test`), and provide stratified/chunked sampling.
- **Public Signatures:**
  ```python
  @dataclass(frozen=True)
  class DatasetSettings:
      target_column: str
      sensitive_columns: list[str]
      task_type: Literal["classification", "regression"]
      positive_label: Any = 1
      id_column: str | None = None

  @dataclass(frozen=True)
  class SplitManifest:
      dataset_id: str
      parquet_path: Path
      train_idx_path: Path
      val_idx_path: Path
      vault_idx_path: Path
      test_idx_path: Path
      row_counts: dict[str, int]
      seed: int

  def load_settings(path: Path) -> DatasetSettings: ...
  def ingest_to_parquet(input_path: Path, out_dir: Path, chunk_size: int = 200_000) -> tuple[Path, dict[str, Any]]: ...
  def create_four_way_split(
      parquet_path: Path,
      settings: DatasetSettings,
      out_dir: Path,
      ratios: tuple[float, float, float, float] = (0.50, 0.20, 0.15, 0.15),
      seed: int = 42,
  ) -> SplitManifest: ...
  def iter_split_chunks(manifest: SplitManifest, split_name: Literal["train", "val", "vault", "test"], chunk_size: int = 100_000) -> Iterator[pl.DataFrame]: ...
  def sample_split(manifest: SplitManifest, split_name: Literal["train", "val"], max_rows: int = 50_000, stratify_col: str | None = None, seed: int = 42) -> pd.DataFrame: ...
  ```
- **Dependencies:** `types.py`, `duckdb`, `polars`.
- **Acceptance Tests:** Disjointness of all 4 splits; deterministic indices across seeds; `sample_split` rejects `"vault"` and `"test"` at runtime (vault guard); chunked ingestion of >1M synthetic rows within <1 GB RAM.

### Step 3: `db/` (SQLAlchemy 2.x + MySQL 8 + Alembic)
- **Purpose:** Persist datasets, models, benchmark scenarios/results, runs, agent steps, chooser versions, chat messages, approvals, and audit logs.
- **Public Signatures:**
  ```python
  def get_engine(database_url: str | None = None) -> Engine: ...
  def get_session() -> Iterator[Session]: ...
  class Repository:
      def __init__(self, session: Session) -> None: ...
      def upsert_dataset(self, ...) -> int: ...
      def register_model(self, ...) -> int: ...
      def create_run(self, ...) -> int: ...
      def append_step(self, run_id: int, step_payload: dict[str, Any]) -> int: ...
      def bulk_insert_benchmark_results(self, rows: list[dict[str, Any]]) -> int: ...
      def fetch_chooser_training_rows(self, exclude_dataset_id: int | None = None, exclude_family: str | None = None) -> list[dict[str, Any]]: ...
      def save_chat_message(self, run_id: int, role: str, content: str, grounded_ok: bool) -> int: ...
      def record_approval(self, run_id: int, decision: Literal["approved", "rejected"], reviewer: str, notes: str) -> int: ...
  ```
- **Dependencies:** `config.py`, `sqlalchemy>=2.0`, `pymysql`, `alembic`.
- **Acceptance Tests:** Alembic upgrade/downgrade cleanly on MySQL 8 and SQLite test DB; unique constraint on `benchmark_results(scenario_id, action)`; batched insert throughput test.

### Step 4: `injectors/` (Controlled Failure Injection)
- **Purpose:** Inject known failures with ground-truth metadata into benchmark datasets/models.
- **Public Signatures:**
  ```python
  @dataclass
  class InjectionResult:
      manifest: SplitManifest
      ground_truth: dict[str, Any]   # failure_type, severity, affected_groups/cols/rate

  def inject_subgroup_drop(manifest: SplitManifest, settings: DatasetSettings, severity: float, seed: int, out_dir: Path) -> InjectionResult: ...
  def inject_noisy_labels(manifest: SplitManifest, settings: DatasetSettings, severity: float, seed: int, out_dir: Path) -> InjectionResult: ...
  def inject_data_shift(manifest: SplitManifest, settings: DatasetSettings, severity: float, seed: int, out_dir: Path) -> InjectionResult: ...
  ```
- **Dependencies:** `data/`.
- **VAULT rule:** Only the Verifier reads VAULT labels and predictions. Scenario construction may apply a feature-only transform to VAULT rows; the callback receives feature columns only. No injection parameter is selected or tuned from VAULT values.
- **Acceptance Tests:** Injection only modifies `train`/`val` (or shifted `val`/`test` for shift); the scenario builder may apply the same TRAIN-derived feature-only transform to VAULT; every injector is deterministic and measurably degrades the targeted metric proportional to `severity`.

### Step 5: `detectors/` (Chunked / Incremental Detectors)
- **Purpose:** Scan validation data in chunks to produce a normalized `ProblemSignature` without loading 10M rows into RAM.
- **Public Signatures:**
  ```python
  @dataclass
  class DetectorReport:
      failure_type: Literal["subgroup_drop", "noisy_labels", "data_shift"]
      detected: bool
      severity_score: float          # 0.0 - 1.0
      details: dict[str, Any]        # per-group scores, PSI/KS per col, OOF noise rate
      rows_scanned: int

  def detect_subgroup_drop(adapter: ModelAdapter, manifest: SplitManifest, settings: DatasetSettings, chunk_size: int = 100_000) -> DetectorReport: ...
  def detect_noisy_labels(adapter: ModelAdapter, manifest: SplitManifest, settings: DatasetSettings, max_rows: int = 50_000, seed: int = 42) -> DetectorReport: ...
  def detect_data_shift(manifest: SplitManifest, settings: DatasetSettings, chunk_size: int = 100_000) -> DetectorReport: ...
  def build_problem_signature(reports: list[DetectorReport]) -> dict[str, float]: ...
  ```
- **Dependencies:** `adapters/`, `data/`.
- **Acceptance Tests:** Each detector flags its matching injected failure (F1 >= 0.85 on benchmark smoke scenarios) and stays below threshold on clean data.

### Step 6: `diagnostics/` (Stratified-Sample Deep Diagnostics)
- **Purpose:** Explain *why* a detected failure occurs using Fairlearn, SHAP, and Evidently on a stratified sample (`max_rows <= 20_000`, `n_jobs <= 2`).
- **Public Signatures:**
  ```python
  def run_fairlearn_diagnostics(adapter: ModelAdapter, val_sample: pd.DataFrame, settings: DatasetSettings) -> dict[str, Any]: ...
  def run_shap_diagnostics(adapter: ModelAdapter, val_sample: pd.DataFrame, settings: DatasetSettings, max_eval: int = 2_000) -> dict[str, Any]: ...
  def run_evidently_diagnostics(train_sample: pd.DataFrame, val_sample: pd.DataFrame, settings: DatasetSettings) -> dict[str, Any]: ...
  ```
- **Dependencies:** `adapters/`, `data/`, `fairlearn`, `shap`, `evidently`.
- **Acceptance Tests:** Returns structured JSON-serializable dicts for both classification and regression; works for both `BLACK_BOX` and `REFITTABLE` adapters.

### Step 7: `repairs/` (Tested Repair Whitelist)
- **Purpose:** Apply deterministic repairs to a cloned model on a training sample first (or full train refit for final candidate), never modifying the original model or reading VAULT.
- **Public Signatures:**
  ```python
  @dataclass
  class RepairResult:
      action_name: str
      repaired_adapter: ModelAdapter
      train_metrics: dict[str, float]
      val_metrics: dict[str, float]
      duration_sec: float
      metadata: dict[str, Any]

  def apply_repair(
      action_name: str,
      adapter: ModelAdapter,
      manifest: SplitManifest,
      settings: DatasetSettings,
      diagnostics: dict[str, Any],
      sample_rows: int | None = 50_000,
      seed: int = 42,
  ) -> RepairResult: ...
  def list_available_repairs(failure_type: str | None = None) -> list[str]: ...
  ```
- **Whitelist Actions:**
  - Subgroup: `subgroup_reweight`, `subgroup_oversample`, `group_threshold_tune`
  - Noisy labels: `drop_suspicious_labels`, `soft_label_retrain`, `robust_sample_weight`
  - Data shift: `importance_reweight`, `retrain_recent_slice`, `drop_unstable_features`
- **Dependencies:** `adapters/`, `data/`, `diagnostics/`.
- **Acceptance Tests:** Every action passes unit test on synthetic failure, never mutates input `adapter`, requires `REFITTABLE` (except post-hoc threshold tuning if applicable), and respects `n_jobs <= 2`.

### Step 8: `verifier/` (Deterministic VAULT Verifier & Critic)
- **Purpose:** Plain Python evaluation on the locked VAULT set. Never uses an LLM. Enforces stop rules, harm guardrails, multi-seed stability, and rollback.
- **Public Signatures:**
  ```python
  @dataclass
  class VerificationDecision:
      accepted: bool
      reason: str
      vault_before: dict[str, float]
      vault_after: dict[str, float]
      worst_group_delta: float       # must be >= -0.02 (no group worse by > ~2 pts)
      leakage_passed: bool
      stop_triggered: bool
      stop_reason: str | None

  def verify_repair(
      original_adapter: ModelAdapter,
      candidate_adapter: ModelAdapter,
      manifest: SplitManifest,
      settings: DatasetSettings,
      target_metric: str,
      target_value: float,
      history: list[dict[str, Any]],
      elapsed_sec: float,
      max_harm_tolerance: float = 0.02,
      time_cap_sec: float = 1800.0,
  ) -> VerificationDecision: ...
  ```
- **Dependencies:** `adapters/`, `data/`.
- **Acceptance Tests:** Rejects candidate if any subgroup drops > 2 points; triggers stop rule on target reached, 3 consecutive non-improving steps, or time cap; passes leakage check.

### Step 9: `chooser/` (Smart Chooser Contextual Bandit & Baselines)
- **Purpose:** Learn repair selection policy from logged past runs (`reward = problem_gain - harm_elsewhere - 0.01 * duration_sec`), evaluate offline on cached grid, and compare against 4 baselines.
- **Public Signatures:**
  ```python
  class SmartChooser:
      def __init__(self, actions: list[str], alpha: float = 1.0, seed: int = 42) -> None: ...
      def fit_from_logs(self, rows: list[dict[str, Any]]) -> None: ...
      def select_action(self, context: np.ndarray, tried_actions: set[str]) -> tuple[str, dict[str, float]]: ...
      def update(self, context: np.ndarray, action: str, reward: float) -> None: ...

  def compute_reward(problem_gain: float, harm_elsewhere: float, duration_sec: float) -> float: ...
  def evaluate_offline(
      grid_df: pd.DataFrame,
      split_mode: Literal["leave_one_dataset_out", "leave_one_family_out"],
  ) -> pd.DataFrame: ...
  ```
- **Dependencies:** `db/`, `types.py`.
- **Acceptance Tests:** Beats `random` and `fixed_playbook` on synthetic cached grid; LODO and LOFO splits contain zero leakage of held-out dataset/family.

### Step 10: `llm/` (Provider Switch, Grounding & Number Checker)
- **Purpose:** Single provider switch (`google_ai_studio | groq | nvidia_nim | deepseek_flash | ollama | fake | template`), evidence-block grounding, retry-once + template fallback, and deterministic number checker.
- **Public Signatures:**
  ```python
  class LLMClient:
      def __init__(self, provider: str | None = None) -> None: ...
      def generate(self, system_prompt: str, user_prompt: str, evidence_block: dict[str, Any]) -> tuple[str, bool]: ...

  def build_evidence_block(run_id: int, repo: Repository) -> dict[str, Any]: ...
  def check_numbers_grounded(response_text: str, evidence_block: dict[str, Any]) -> tuple[bool, list[float]]: ...
  ```
- **Dependencies:** `config.py`, `db/`.
- **Acceptance Tests:** Uses `fake` in all tests; rejects any response containing a number absent from `evidence_block`; retries once on simulated rate limit then falls back to `template`.

### Step 11: `agents/` (LangGraph 6-Agent Workflow & Event Emitter)
- **Purpose:** Orchestrate Inspector -> Investigator -> Strategist -> Fixer -> Verifier loop (sequential, parallel-specialist, and parallel-trial topologies) and emit real events to MySQL + SSE.
- **Public Signatures:**
  ```python
  def build_agent_graph(mode: Literal["plain_loop", "sequential_6", "parallel_critic"] = "parallel_critic") -> CompiledStateGraph: ...
  def run_repair_session(
      run_id: int,
      adapter: ModelAdapter,
      manifest: SplitManifest,
      settings: DatasetSettings,
      repo: Repository,
      event_bus: EventBus,
      mode: str = "parallel_critic",
  ) -> dict[str, Any]: ...
  ```
- **Dependencies:** `adapters/`, `data/`, `detectors/`, `diagnostics/`, `repairs/`, `verifier/`, `chooser/`, `llm/`, `db/`.
- **Acceptance Tests:** Emits ordered real events; handles "no safe repair found, original model kept"; runs with `fake` LLM.

### Step 12: `benchmark/` (Chunked Benchmark & Scaling Profiler)
- **Purpose:** Run 10–20 datasets x model families x 3 failures x severities x seeds in resumable chunks, persist to MySQL after every scenario, and measure 10k–10M scaling curves.
- **Public Signatures:**
  ```python
  def run_benchmark_chunk(
      dataset_names: list[str],
      model_families: list[str],
      failure_types: list[str],
      severities: list[float],
      seeds: list[int],
      max_rows: int = 50_000,
      repo: Repository | None = None,
  ) -> int: ...
  def run_scaling_benchmark(row_counts: list[int] = [10_000, 100_000, 1_000_000, 10_000_000]) -> list[dict[str, Any]]: ...
  ```
- **Dependencies:** `data/`, `adapters/`, `injectors/`, `detectors/`, `diagnostics/`, `repairs/`, `verifier/`, `db/`.
- **Acceptance Tests:** Resuming a chunk skips `(scenario_id, action)` pairs already in `benchmark_results`; `run_scaling_benchmark` records real `wall_sec` and `peak_rss_mb`.

### Step 13: `api/` (FastAPI REST + SSE) & `frontend/` (React + Vite + TS + Tailwind + Recharts)
- **Purpose:** Expose runs, SSE event stream, replay, grounded chat, chooser comparisons, benchmark explorer, scaling curves, approvals, and registry.
- **Dependencies:** `agents/`, `db/`, `llm/`, `chooser/`.
- **Acceptance Tests:** SSE stream emits real backend events; polling fallback returns identical event list; every UI progress widget maps to a real event type.

---

## 3. 12-Week Plan & Checkpoints

| Week | Member 1 (Data & Eval) | Member 2 (ML Research) | Member 3 (Agents & LLM) | Member 4 (Backend, MySQL & React) |
|---|---|---|---|---|
| **1** | `data/io.py`, `settings_loader.py`, Parquet+DuckDB/Polars | `adapters/base.py`, `loader.py`, `sklearn_adapter.py` | `config.py`, `types.py`, `llm/client.py` (`fake`+`template`) | MySQL 8 setup, `db/engine.py`, `db/models.py`, Alembic init |
| **2** | `data/splits.py` (4-way + VAULT guard), `sampler.py` | `xgboost_adapter.py`, `lightgbm_adapter.py`, `catboost_adapter.py` | `llm/grounding.py`, `llm/number_checker.py`, hosted providers | `db/repository.py`, batched inserts, MySQL indexes |
| **3** | `injectors/` (subgroup, noise, shift) + accuracy tests | `detectors/` (chunked PSI/KS, subgroup, OOF noise) | `verifier/evaluator.py`, `critic.py`, `stop_rules.py` | **CHECKPOINT 1:** FastAPI skeleton + MySQL CRUD + `/health` & `/runs` |
| **4** | `benchmark/datasets.py` (10–20 datasets + row caps) | `diagnostics/` (Fairlearn, SHAP, Evidently on sample) | `agents/state.py`, `agents/events.py`, `agents/nodes.py` | SSE `/runs/{id}/events` + polling fallback + event schema |
| **5** | `benchmark/runner.py` (resumable chunks -> MySQL) | `repairs/subgroup_repairs.py`, `noise_repairs.py` | `agents/graph.py` (sequential 6-agent loop + MLflow log) | Auth-free local UI shell: Vite + TS + Tailwind + `api/client.ts` |
| **6** | Minimal-demo benchmark chunk (<=50k, sklearn+XGB) | `repairs/shift_repairs.py`, `repairs/registry.py` | Parallel specialist workers + parallel repair trials | **CHECKPOINT 2:** React skeleton + Start Run + Live Agent Timeline |
| **7** | Full benchmark grid chunks (LightGBM + CatBoost) | `chooser/reward.py`, `chooser/bandit.py` (LinUCB/TS) | `agents/nodes.py` Chat Assistant + approval gate | Pages: Changes, Detector Scores, Diagnostics, Group Comparison |
| **8** | Complete cached grid in MySQL | `chooser/baselines.py`, `chooser/offline_eval.py` (LODO/LOFO) | Ablation runner (`plain_loop` vs `seq_6` vs `parallel_critic`) | Pages: Repair Attempts (incl. rejected), Chooser Compare, Approvals |
| **9** | **CHECKPOINT 3:** `benchmark/scaling.py` (10k–10M curves) | Tune Smart Chooser & verify LODO/LOFO beats baselines | End-to-end agent + LLM stress & rate-limit fallback tests | Pages: Benchmark Explorer, Scaling Curves, Run History, Registry, Settings |
| **10** | Run final benchmark & scaling measurements | Analyze per-family & per-failure chooser gains/regret | Replay mode verification (`Replay of run #N`) | Frontend polish, real-event audit test, Dockerfile/compose |
| **11** | Full integration & regression test suite | Freeze ML modules & repair whitelist | Freeze agent graphs & LLM prompt templates | E2E tests (backend + Playwright/Vitest UI event checks) |
| **12** | Final charts, honest failure reporting, paper tables | Review RECLAIM paper ML sections | Review agent/LLM sections & demo script | Final demo rehearsal & README |

- **Minimal-Demo Cut Line (if behind schedule at Week 8):** 3 core failure types, `sklearn` + `xgboost` adapters, `<=50k` rows, sequential 6-agent loop, grounded Chat Assistant, and core UI views (Start Run, Live Agent Timeline, Chat, Changes, Repair Attempts, Approvals).

---

## 4. Full MySQL 8 Schema (DDL), Indexes & Alembic Plan

```sql
CREATE TABLE datasets (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(128) NOT NULL UNIQUE,
    source ENUM('upload','openml','uci','sklearn') NOT NULL,
    parquet_path VARCHAR(512) NOT NULL,
    row_count BIGINT NOT NULL,
    col_count INT NOT NULL,
    settings_json JSON NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE models (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    dataset_id BIGINT NULL,
    name VARCHAR(128) NOT NULL,
    model_family ENUM('sklearn','xgboost','lightgbm','catboost','mlp','onnx') NOT NULL,
    adapter_level ENUM('black_box','refittable') NOT NULL,
    task_type ENUM('classification','regression') NOT NULL,
    artifact_path VARCHAR(512) NOT NULL,
    preprocessor_path VARCHAR(512) NULL,
    library_versions_json JSON NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_models_dataset FOREIGN KEY (dataset_id) REFERENCES datasets(id)
) ENGINE=InnoDB;

CREATE TABLE scenarios (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    dataset_id BIGINT NOT NULL,
    model_id BIGINT NOT NULL,
    failure_type ENUM('subgroup_drop','noisy_labels','data_shift','calibration','missing_data','shortcut') NOT NULL,
    severity DECIMAL(4,3) NOT NULL,
    seed INT NOT NULL,
    dataset_rows BIGINT NOT NULL,
    ground_truth_json JSON NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_scenario (dataset_id, model_id, failure_type, severity, seed),
    KEY idx_scenarios_filter (failure_type, dataset_id, model_id),
    CONSTRAINT fk_scen_dataset FOREIGN KEY (dataset_id) REFERENCES datasets(id),
    CONSTRAINT fk_scen_model FOREIGN KEY (model_id) REFERENCES models(id)
) ENGINE=InnoDB;

CREATE TABLE runs (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    dataset_id BIGINT NOT NULL,
    model_id BIGINT NOT NULL,
    scenario_id BIGINT NULL,
    topology ENUM('plain_loop','sequential_6','parallel_critic') NOT NULL DEFAULT 'parallel_critic',
    status ENUM('queued','running','awaiting_approval','completed','no_safe_repair','failed') NOT NULL,
    original_metrics_json JSON NULL,
    final_metrics_json JSON NULL,
    accepted_repair VARCHAR(64) NULL,
    mlflow_run_id VARCHAR(64) NULL,
    started_at TIMESTAMP NULL,
    finished_at TIMESTAMP NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    KEY idx_runs_status_created (status, created_at),
    CONSTRAINT fk_runs_dataset FOREIGN KEY (dataset_id) REFERENCES datasets(id),
    CONSTRAINT fk_runs_model FOREIGN KEY (model_id) REFERENCES models(id),
    CONSTRAINT fk_runs_scenario FOREIGN KEY (scenario_id) REFERENCES scenarios(id)
) ENGINE=InnoDB;

CREATE TABLE steps (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    run_id BIGINT NOT NULL,
    seq_no INT NOT NULL,
    agent_name VARCHAR(32) NOT NULL,
    event_type VARCHAR(48) NOT NULL,
    status_text VARCHAR(255) NOT NULL,
    payload_json JSON NOT NULL,
    duration_ms INT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_run_seq (run_id, seq_no),
    KEY idx_steps_run_event (run_id, event_type),
    CONSTRAINT fk_steps_run FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE benchmark_results (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    scenario_id BIGINT NOT NULL,
    action VARCHAR(64) NOT NULL,
    model_family VARCHAR(32) NOT NULL,
    dataset_id BIGINT NOT NULL,
    context_json JSON NOT NULL,
    metrics_before_json JSON NOT NULL,
    metrics_after_json JSON NOT NULL,
    problem_gain DOUBLE NOT NULL,
    harm_elsewhere DOUBLE NOT NULL,
    duration_sec DOUBLE NOT NULL,
    reward DOUBLE NOT NULL,
    accepted TINYINT(1) NOT NULL,
    reject_reason VARCHAR(255) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_scenario_action (scenario_id, action),
    KEY idx_bench_chooser_read (dataset_id, model_family, action),
    KEY idx_bench_scenario (scenario_id),
    CONSTRAINT fk_bench_scen FOREIGN KEY (scenario_id) REFERENCES scenarios(id)
) ENGINE=InnoDB;

CREATE TABLE chooser_versions (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    algorithm ENUM('linucb','thompson_sampling') NOT NULL,
    train_filter_json JSON NOT NULL,
    weights_path VARCHAR(512) NOT NULL,
    eval_metrics_json JSON NOT NULL,
    trained_on_rows INT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE chat_messages (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    run_id BIGINT NOT NULL,
    role ENUM('user','assistant','system') NOT NULL,
    provider VARCHAR(32) NULL,
    content TEXT NOT NULL,
    numbers_verified TINYINT(1) NOT NULL DEFAULT 1,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    KEY idx_chat_run (run_id, created_at),
    CONSTRAINT fk_chat_run FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE approvals (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    run_id BIGINT NOT NULL UNIQUE,
    decision ENUM('approved','rejected') NOT NULL,
    reviewer VARCHAR(64) NOT NULL,
    notes TEXT NULL,
    decided_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_app_run FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE audit_log (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    actor VARCHAR(64) NOT NULL,
    action VARCHAR(64) NOT NULL,
    entity_type VARCHAR(32) NOT NULL,
    entity_id BIGINT NULL,
    details_json JSON NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    KEY idx_audit_entity (entity_type, entity_id)
) ENGINE=InnoDB;
```

**Alembic Plan:** `0001_initial_schema.py` creates all 10 tables; `0002_scaling_runs.py` (if needed) adds a `scaling_benchmarks` table. SQLAlchemy URL in `.env` switches seamlessly between `mysql+pymysql://...` (prod/benchmark) and `sqlite:///./dev.db` (unit tests).

---

## 5. Event Schema & Frontend View-to-Endpoint-to-Event Map

### Event Schema (Backend SSE & Polling)
Every event persisted in `steps` and streamed via `GET /api/runs/{run_id}/events` has:
```json
{
  "run_id": 42,
  "seq_no": 7,
  "timestamp": "2026-11-30T10:15:02Z",
  "agent": "Inspector | Investigator | Strategist | Fixer | Verifier | System",
  "event_type": "run_started | detector_progress | detector_result | diagnostic_result | chooser_selected | repair_started | repair_attempt_result | verifier_result | stop_triggered | run_finished | run_failed",
  "status_text": "Running subgroup check on 14 groups (chunk 2/5)",
  "progress": { "current": 2, "total": 5 },
  "payload": {}
}
```
- **Rule:** Frontend spinners/bars render **only** when `run.status === "running"` and display the latest real `status_text` and `progress.current / progress.total` from `steps`. Replay mode fetches recorded `steps` and displays a mandatory banner: `"Replay of run #N"`.

### Frontend View-to-Endpoint-to-Event Map

| View | Key Components | REST Endpoints | Driven by Events |
|---|---|---|---|
| **Start Run** | `UploadModelForm`, `DatasetSettingsForm`, `RunConfigPanel` | `POST /api/runs`, `GET /api/registry/models` | `run_started` |
| **Live Agent Timeline** | `RealTimeline`, `LiveStepCard`, `ReplayBanner` | `GET /api/runs/{id}/events` (SSE + poll fallback) | All `steps` events |
| **Chat** | `ChatWindow`, `EvidenceCitations`, `ProviderBadge` | `POST /api/runs/{id}/chat`, `GET /api/runs/{id}/chat` | `run_finished` (enables full summary) |
| **Changes** | `BeforeAfterMetrics`, `MetricDeltaCards` | `GET /api/runs/{id}/summary` | `verifier_result`, `run_finished` |
| **Detector Scores** | `DetectorBarChart`, `ChunkScanCounter` | `GET /api/runs/{id}/detectors` | `detector_progress`, `detector_result` |
| **Diagnostics Results** | `ShapFeatureChart`, `FairlearnSummary`, `DriftTable` | `GET /api/runs/{id}/diagnostics` | `diagnostic_result` |
| **Group Comparison** | `SubgroupMetricsChart`, `WorstGroupAlert` | `GET /api/runs/{id}/groups` | `detector_result`, `verifier_result` |
| **Repair Attempts** | `RepairAttemptTable`, `RejectedReasonBadge` | `GET /api/runs/{id}/repairs` | `repair_started`, `repair_attempt_result`, `verifier_result` |
| **Chooser Compare** | `BanditVsBaselinesChart`, `RegretTable` | `GET /api/chooser/compare` | — (reads `benchmark_results`) |
| **Benchmark Explorer** | `ScenarioFilterBar`, `BenchmarkGridTable` | `GET /api/benchmark/results` | — |
| **Scaling Curves** | `RuntimeVsRowsChart`, `MemoryVsRowsChart` | `GET /api/benchmark/scaling` | — |
| **Run History** | `RunsTable`, `ReplayTriggerButton` | `GET /api/runs` | `run_started`, `run_finished` |
| **Approvals** | `ApprovalDecisionForm`, `ExportModelButton` | `POST /api/runs/{id}/approve`, `GET /api/runs/{id}/export` | `run_finished` |
| **Model/Adapter Registry** | `AdapterTable`, `VersionWarningList` | `GET /api/registry/models`, `POST /api/registry/models` | — |
| **Settings** | `LLMProviderSelect`, `HealthStatusPanel` | `GET /api/settings/llm`, `PUT /api/settings/llm` | — |

---

## 6. Test Plan

1. **Unit Tests:** Every injector, detector, diagnostic, repair, reward function, stop rule, and number checker.
2. **VAULT Leakage Test:** Instrument `SplitManifest` / `sample_split` / `iter_split_chunks` in a pytest fixture; assert `vault` row IDs never appear in `train`, `val`, diagnostics, or `repair.fit()`.
3. **Injector Accuracy:** Assert each injector shifts its target metric monotonically across severities `[0.1, 0.3, 0.5]`.
4. **Adapter Contract Tests:** Parameterized pytest suite over `sklearn`, `xgboost` (sklearn + `.json` + raw `Booster`), `lightgbm` (sklearn + `.txt`), `catboost` (sklearn + `.cbm`) checking `predict`, `predict_proba`, `clone_unfitted`, `fit(sample_weight=...)`, and version mismatch warnings.
5. **Reproducibility:** Fixed seeds produce bit-for-bit (or `1e-6`) identical splits, injections, and repair metrics. Splits are row-based; duplicate and entity-linked rows can cross boundaries until planned group-aware splitting in M3.
6. **Chooser Generalization:** Offline LODO and LOFO tests asserting Smart Chooser outperforms `random` and `fixed_playbook` on held-out datasets and model families.
7. **Scaling Tests:** Automated smoke test at `10k` and `100k` rows (plus measured `1M`–`10M` benchmark script) asserting peak RSS stays within budget.
8. **Real-Event UI Mapping Test:** `test_api_sse.py` + frontend unit test verifying every progress indicator/status string in React components consumes a valid `EventType` from `events.ts` with no hardcoded fake timers.
9. **E2E Test:** Upload/benchmark model -> run LangGraph loop with `fake` LLM -> verify on VAULT -> approve -> grounded chat query passes number checker.

---

## 7. Evaluation Plan

- **Research Questions:**
  - **RQ1:** Does RECLAIM's Smart Chooser select repairs with higher net reward (`gain - harm - time`) than `random`, `try-everything`, `fixed_playbook`, and `LLM-only`?
  - **RQ2:** Does the Smart Chooser generalize to unseen datasets (LODO) and unseen model families (LOFO)?
  - **RQ3:** Does parallel specialist/trial execution + critic verification improve repair success rate or latency over a plain loop and 6 sequential agents?
  - **RQ4:** How do runtime and peak memory scale from 10k to 10M rows?
- **Metrics:** `% of best possible gain`, `compute used (sec)`, `cumulative regret`, `steps to success`, `rejected-repair rate`, `vault harm rate`.
- **Ablations:** `plain_loop` vs `sequential_6` vs `parallel_critic`.
- **Scaling Curve:** Measured `wall_sec` and `peak_rss_mb` at `10k, 100k, 1M, 10M` rows (report exact hardware & only what was actually executed).
- **Honest Failure Reporting:** Explicitly report scenarios where `"no safe repair found, original model kept"` occurred, rejected repair rates, and any model family or severity where repairs failed to recover performance without harming another subgroup.

---

## 8. Ready-to-Paste AI Coding Assistant Prompts (Per Module)

- **Prompt 1 (`adapters/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 1 of `docs/PLAN.md`. Implement `src/modelmedic/adapters/` (`base.py`, `loader.py`, `sklearn_adapter.py`, `xgboost_adapter.py`, `lightgbm_adapter.py`, `catboost_adapter.py`) with exact signatures from `docs/PLAN.md`. Write `tests/test_adapters.py` covering all 4 families, raw `xgboost.Booster`, version mismatch warnings, and `BLACK_BOX` vs `REFITTABLE` contracts. Run pytest."*
- **Prompt 2 (`data/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 2 of `docs/PLAN.md`. Implement `src/modelmedic/data/` (`io.py`, `splits.py`, `sampler.py`, `settings_loader.py`) using Parquet + DuckDB/Polars. Enforce VAULT isolation in `sample_split`. Write `tests/test_data_splits.py` including VAULT leakage assertions and chunked reading tests. Run pytest."*
- **Prompt 3 (`db/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Sections 2 & 4 of `docs/PLAN.md`. Implement `src/modelmedic/db/` (`engine.py`, `models.py`, `repository.py`) with SQLAlchemy 2.x and create the initial Alembic migration matching Section 4 DDL. Support MySQL 8 via `.env` and SQLite for pytest. Write `tests/test_db.py` and run pytest."*
- **Prompt 4 (`injectors/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 4 of `docs/PLAN.md`. Implement `src/modelmedic/injectors/` (`subgroup_drop.py`, `noisy_labels.py`, `data_shift.py`). Ensure VAULT rows are never altered. Write `tests/test_injectors.py` verifying monotonic degradation across severities. Run pytest."*
- **Prompt 5 (`detectors/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 5 of `docs/PLAN.md`. Implement chunked detectors in `src/modelmedic/detectors/` (`subgroup_detector.py`, `noise_detector.py`, `shift_detector.py`, `build_problem_signature`). Write `tests/test_detectors.py` and run pytest."*
- **Prompt 6 (`diagnostics/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 6 of `docs/PLAN.md`. Implement `src/modelmedic/diagnostics/` (`fairlearn_diag.py`, `shap_diag.py`, `evidently_diag.py`) operating on stratified samples with `n_jobs<=2`. Write `tests/test_diagnostics.py` and run pytest."*
- **Prompt 7 (`repairs/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 7 of `docs/PLAN.md`. Implement the repair whitelist in `src/modelmedic/repairs/` (`registry.py`, `subgroup_repairs.py`, `noise_repairs.py`, `shift_repairs.py`) ensuring original adapters are never mutated and VAULT labels/predictions are never read outside the Verifier. Write `tests/test_repairs.py` and run pytest."*
- **Prompt 8 (`verifier/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 8 of `docs/PLAN.md`. Implement plain-code VAULT verification in `src/modelmedic/verifier/` (`evaluator.py`, `critic.py`, `stop_rules.py`) with `max_harm_tolerance=0.02`, leakage checks, and rollback. Write `tests/test_verifier.py` and run pytest."*
- **Prompt 9 (`chooser/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 9 of `docs/PLAN.md`. Implement `src/modelmedic/chooser/` (`bandit.py`, `reward.py`, `baselines.py`, `offline_eval.py`) supporting LinUCB/Thompson Sampling and LODO/LOFO evaluation. Write `tests/test_chooser.py` and run pytest."*
- **Prompt 10 (`llm/`):** *"Read `AGENTS.md`, `.agents/rules/llm-rules.md`, and Section 2 Step 10 of `docs/PLAN.md`. Implement `src/modelmedic/llm/` (`client.py`, `grounding.py`, `number_checker.py`) with the single provider switch, retry-once + template fallback, and strict numeric verification. Write `tests/test_llm_grounding.py` using `fake` provider and run pytest."*
- **Prompt 11 (`agents/`):** *"Read `AGENTS.md`, `.agents/rules/project-context.md`, and Section 2 Step 11 of `docs/PLAN.md`. Implement the LangGraph 6-agent workflow and real-time `EventBus` in `src/modelmedic/agents/` (`state.py`, `nodes.py`, `graph.py`, `events.py`) supporting `plain_loop`, `sequential_6`, and `parallel_critic`. Write `tests/test_agents.py` and run pytest."*
- **Prompt 12 (`benchmark/`):** *"Read `AGENTS.md`, `.agents/rules/python-style.md`, and Section 2 Step 12 of `docs/PLAN.md`. Implement `src/modelmedic/benchmark/` (`datasets.py`, `runner.py`, `scaling.py`) with resumable chunked execution, batched MySQL writes, and RSS memory profiling. Write `tests/test_scaling.py` and run pytest."*
- **Prompt 13 (`api/`):** *"Read `AGENTS.md`, `.agents/rules/project-context.md`, and Sections 2 & 5 of `docs/PLAN.md`. Implement FastAPI routes and SSE streaming in `src/modelmedic/api/` matching the Section 5 view-to-endpoint-to-event map. Write `tests/test_api_sse.py` and `tests/test_e2e.py`. Run pytest."*
- **Prompt 14 (`frontend/`):** *"Read `AGENTS.md`, `.agents/rules/react-style.md`, and Section 5 of `docs/PLAN.md`. Implement `frontend/src/api/client.ts`, `frontend/src/types/events.ts`, and all 15 views using React + Vite + TS + Tailwind + Recharts. Ensure every progress indicator is driven strictly by real backend SSE/polling events and replay mode shows `'Replay of run #N'`. Run typecheck and build."*

---

## 9. Top 10 Risks & Definition of Done

### Top 10 Risks & Mitigations
1. **OOM on 8 GB dev laptops (~2 GB free):** Cap `n_jobs<=2`, stream Parquet via DuckDB/Polars, sample diagnostics/repairs first.
2. **VAULT data leakage:** Enforce runtime guard in `sample_split`/`iter_split_chunks` + automated leakage test in CI.
3. **Pickle security & version mismatches:** Warn on `.pkl`/`.joblib` loads, prefer native formats (`.json`/`.txt`/`.cbm`), log & warn on library version drift.
4. **Benchmark grid explosion:** Cap rows (`<=50k` for grid), sample scenarios, persist after every scenario in resumable chunks.
5. **Hosted LLM rate limits / outages:** Retry once, then fall back to deterministic `template` provider; use `fake` in all tests.
6. **LLM hallucinating metrics:** Enforce deterministic `number_checker.py` rejecting any number not in the saved run evidence block.
7. **Repair harms another subgroup:** Verifier enforces `worst_group_delta >= -0.02` on VAULT and rolls back unsafe repairs.
8. **Fake/misleading UI progress:** Tie every spinner/bar strictly to backend `EventType` payloads and test in `test_api_sse.py`.
9. **MySQL setup friction across teammates:** Use SQLAlchemy 2.x + Alembic with SQLite fallback for local unit tests and optional `docker-compose.yml` for MySQL 8.
10. **Schedule slip:** Enforce the Week 8 minimal-demo cut line (3 core failures, `sklearn` + `xgboost`, `<=50k` rows, sequential loop).

### Definition of Done Checklist
- [ ] All 4 model-family adapters pass contract tests (`sklearn`, `xgboost`, `lightgbm`, `catboost`).
- [ ] 4-way split + VAULT leakage test passes with zero leakage.
- [ ] MySQL 8 schema migrated cleanly via Alembic and benchmark results persist per scenario.
- [ ] All 3 core failure types have working injectors, chunked detectors, diagnostics, and repairs.
- [ ] Plain-code Verifier enforces harm bounds, stop rules, and rollback without LLM calls.
- [ ] Smart Chooser beats `random` and `fixed_playbook` on LODO and LOFO offline evaluations.
- [ ] `llm/client.py` passes number-checker and rate-limit fallback tests using `fake` provider.
- [ ] FastAPI SSE + all 15 React views work end-to-end with zero fake progress indicators.
- [ ] Measured scaling curve (10k–10M rows) recorded and reported honestly.
- [ ] RECLAIM paper draft / evaluation tables and ModelMedic demo rehearsed.

---

## 10. Milestone 3 Scope (Next)

- **LLM Chooser Arms & Playbook Comparison:** Evaluate `LLMOnlySlot` and hybrid bandit+LLM arms (`llm_shortlist_then_bandit`, `bandit_propose_then_llm_rerank`) head-to-head against `fixed_playbook` and `SmartChooser` on the powered benchmark (without ever giving the LLM access to VAULT or Verifier decisions).
- **Multi-Provider LLM Grounding & Number Checker:** Complete `llm/grounding.py` and `llm/number_checker.py` using the provider-agnostic OpenAI-compatible client (`llm/client.py`, retry-once + `template`/`fake` fallback), ensuring every generated explanation cites only verified numbers from MySQL run logs.
- **Agent Orchestration, API & React Dashboard Integration:** Wire `agents/` (`Inspector`, `Investigator`, `Strategist`, `Fixer`, `Verifier`, `Chat Assistant`), complete FastAPI endpoints (`api/`), and build the React + Vite + TypeScript + Recharts dashboard driven strictly by real SSE/polling `steps` events.
- **New M3 Repair Ideas (from M2 Failure Analysis):**
  - **Model-family-switch repair:** Escalate from misspecified linear models (e.g., `logreg` on nonlinear subgroup boundaries) to tree/boosted families when `clean, misspecified` or cross-group trade-off errors occur.
  - **Labeled recent-data shift repair:** Support optional labeled recent-slice adaptation/retraining to handle out-of-support feature shifts (`mean_scale`), which importance reweighting and threshold tuning cannot fix without labeled shifted examples.

---

## 11. Milestone 4 (Optional Extension): Image-Model Support via Embeddings

> **Gate (D-M4-01):** Do NOT start Milestone 4 until: (1) the tabular pipeline works end-to-end, (2) full benchmark results exist, (3) the dashboard and grounded chatbot run, and (4) the RECLAIM report draft is complete.

- **Scope:** Image-classification debugging and repair via frozen feature embeddings (tabularized representation).
- **Components:**
  - `image_loader`: Load image datasets + metadata/labels lazily in batches.
  - `ImageEmbeddingAdapter` (`BLACK_BOX`): Wrap an image classifier/backbone as `AdapterLevel.BLACK_BOX` for detection and diagnosis.
  - `embedding_extractor`: Extract fixed-size embeddings from a frozen backbone on a stratified sample/batch.
  - `replacement_head_repair`: Train a lightweight linear/MLP replacement head on extracted embeddings (reusing tabular subgroup/noise/shift repairs without fine-tuning the backbone).
  - `zero_shot_group_estimate`: Optional zero-shot subgroup discovery/estimation, **explicitly labelled as an estimate** in all findings and reports.
