"""Shared FastAPI dependencies for DB engine, AppSettings, background worker, and chat limits."""

from __future__ import annotations

import os
import tempfile
import threading
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from sqlalchemy import Engine

from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import get_engine
from modelmedic.db.models import Run
from modelmedic.types import PipelineResult

_CHAT_MAX_PER_MIN = 10


def get_db_engine(request: Request) -> Engine:
    """Return configured SQLAlchemy engine (lazy-initializing from env if unset)."""
    eng: Engine | None = getattr(request.app.state, "engine", None)
    if eng is None:
        eng = get_engine()
        request.app.state.engine = eng
    return eng


def get_app_settings(request: Request) -> AppSettings:
    """Return non-secret `AppSettings` bound to `app.state` (or safe local defaults)."""
    cfg: AppSettings | None = getattr(request.app.state, "app_settings", None)
    if cfg is None:
        data_dir = Path(os.getenv("DATA_DIR", tempfile.gettempdir())) / "modelmedic_api"
        cfg = AppSettings(
            _env_file=None,  # type: ignore[call-arg]
            data_dir=data_dir,
            memory_limit_mb=int(os.getenv("MEMORY_LIMIT_MB", "1024")),
            mlflow_uri=os.getenv("MLFLOW_URI", f"sqlite:///{(data_dir / 'mlflow.db').as_posix()}"),
            DATABASE_URL=os.getenv(
                "DATABASE_URL", "mysql+pymysql://user:password@localhost:3306/modelmedic"
            ),
            n_jobs=min(2, int(os.getenv("N_JOBS", "1"))),
            llm_provider=os.getenv("LLM_PROVIDER", "fake"),
            llm_enabled=os.getenv("LLM_ENABLED", "false").lower() == "true",
        )
        request.app.state.app_settings = cfg
    return cfg


def extract_pipeline_result(run: Run) -> PipelineResult | None:
    """Deserialize stored `PipelineResult` from `Run.final_metrics_json` if present."""
    fm = run.final_metrics_json
    if isinstance(fm, dict) and "_pipeline_result" in fm:
        return PipelineResult.model_validate(fm["_pipeline_result"])
    return None


def get_run_or_404(repo_get_fn: Any, run_id: int) -> Run:
    run = repo_get_fn(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")
    return run


class PerRunChatLimiter:
    """Thread-safe per-run sliding-window rate limiter (default 10 requests/minute)."""

    def __init__(self, max_per_min: int = _CHAT_MAX_PER_MIN) -> None:
        self.max_per_min = max_per_min
        self._lock = threading.Lock()
        self._hits: dict[int, deque[float]] = defaultdict(deque)

    def check_and_record(self, run_id: int, now: float) -> bool:
        with self._lock:
            q = self._hits[run_id]
            cutoff = now - 60.0
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_per_min:
                return False
            q.append(now)
            return True
