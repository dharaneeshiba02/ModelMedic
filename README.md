# ModelMedic (RECLAIM) — Setup & Development Guide

## Prerequisites
- Python 3.11+ (verified on **Python 3.12.10**)
- Git

### Verified Package Versions (`.venv`, Python 3.12.10)
`polars==2.2.0`, `duckdb==2.0.1`, `pandas==3.1.1`, `pyarrow==26.0.1`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `joblib==1.6.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.3`, `mlflow==3.18.0`, `sqlalchemy==2.1.9`, `alembic==1.20.1`, `pymysql==1.2.4`, `fastapi==0.165.0`, `uvicorn==0.55.0`, `httpx==0.29.0`, `python-dotenv==1.2.4`, `pytest==9.2.0`, `ruff==0.17.6`

## Setup

```bash
# 1. Create and activate virtual environment (Python 3.12 recommended)
py -3.12 -m venv .venv    # Windows (if multiple Python versions installed)
python -m venv .venv      # macOS / Linux / single Python 3.12

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install all dependencies (including dev tools)
pip install -e ".[dev]"

# 3. Copy the example env file and fill in your values
copy .env.example .env     # Windows
cp .env.example .env       # macOS/Linux
```

## Running Tests

```bash
# Fast tests only (no network, no large data)
pytest -q

# Include slow 1M-row scale tests
pytest -q -m slow

# Single file
pytest tests/test_data_splits.py -v
```

### Long runs (End-to-End Benchmark)

Run the powered end-to-end benchmark in chunks or full mode from PowerShell (resumable, `Ctrl+C` safe after the current scenario finishes, logs written to `data/benchmarks/benchmark_<size>.log`):

```powershell
# Start or resume medium benchmark (reuses finished scenarios in --out)
.venv\Scripts\python.exe scripts\run_benchmark.py --size medium --out data

# Run in chunks of 10 scenarios
.venv\Scripts\python.exe scripts\run_benchmark.py --size medium --chunk 10 --out data
```

## Linting & Type Checking

```bash
ruff check .
mypy src/
```

## MySQL setup

ModelMedic uses **MySQL 8 Community Server** (free) at runtime via `DATABASE_URL` in `.env` (SQLite is reserved for isolated unit tests only).

1. Install **MySQL 8 Community Server** (`https://dev.mysql.com/downloads/mysql/` or `winget install Oracle.MySQL`) and ensure the MySQL service is running.
2. Run the setup helper:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_mysql.ps1
   ```
3. Type your MySQL `root` password and a new password for `modelmedic_user` **only into the hidden prompt** (passwords are never echoed, logged, stored in shell history, or written to tracked files). The script creates `modelmedic` and `modelmedic_test`, writes URL-encoded credentials to local `.env`, runs `alembic upgrade head`, runs `pytest -q -m mysql`, and confirms `.env` is ignored by Git.
4. Run only the live MySQL integration tests anytime with:
   ```powershell
   pytest -q -m mysql
   ```
   `tests/conftest.py` loads `.env` automatically (`override=False`) and runs `pytest -m mysql` tests in `pytest -q` whenever `MYSQL_TEST_URL` is set (requiring a `*_test` database distinct from `DATABASE_URL`). If `MYSQL_TEST_URL` is unset, those tests skip with a reminder to run `scripts\setup_mysql.ps1`.

## Database Migrations (Alembic)

```bash
# Apply latest migrations (MySQL 8 for runtime via DATABASE_URL in .env; SQLite is for unit tests only)
alembic upgrade head

# Create a new migration (after changing db/models.py)
alembic revision --autogenerate -m "describe the change"
```

## Project Structure

```
src/modelmedic/   Python package (data, adapters, injectors, db, api, ...)
tests/            Pytest test suite
docs/             Design documents (PLAN.md, PROGRESS.md, DECISIONS.md, M1_TRACKER.md)
alembic/          Database migration scripts
frontend/         React + Vite + TypeScript dashboard (later milestones)
```

## Branch Rules

- **Never commit to main.** All work happens on a named branch (currently `Shiba`).
- Commit after each module with its tests passing.
- Keep `.env`, `.venv/`, `data/`, `*.pkl`, `*.parquet`, `mlruns/`, and `*.db` out of Git (all in `.gitignore`).
