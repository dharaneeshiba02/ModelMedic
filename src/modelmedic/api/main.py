"""FastAPI application factory, /health endpoint, safe error handler, and local CORS.

Local demo mode: no authentication is required for local localhost/127.0.0.1 use.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, select, text

from modelmedic import __version__
from modelmedic.api import (
    routes_analysis,
    routes_chat,
    routes_chooser,
    routes_registry,
    routes_runs,
)
from modelmedic.api.event_bus import EventBus
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import get_engine, get_session
from modelmedic.db.models import Run
from modelmedic.types import RunEventType


def _check_db_reachable(engine: Engine | None) -> bool:
    if engine is None:
        return False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def _recover_interrupted_runs(engine: Engine, event_bus: EventBus) -> None:
    """Mark any queued/running runs left from a prior process as failed with a clear event."""
    msg = "Run interrupted by API restart before completion."
    interrupted_ids: list[int] = []
    with get_session(engine=engine) as session:
        stale = list(
            session.scalars(select(Run).where(Run.status.in_(("queued", "running"))))
        )
        now = datetime.now(UTC)
        for run in stale:
            run.status = "failed"
            run.finished_at = now
            run.final_metrics_json = {**(run.final_metrics_json or {}), "error": msg}
            interrupted_ids.append(run.id)
    for rid in interrupted_ids:
        event_bus.emit(rid, "System", RunEventType.RUN_FAILED, msg)


def create_app(
    engine: Engine | None = None,
    event_bus: EventBus | None = None,
    frontend_origin: str | None = None,
    app_settings: AppSettings | None = None,
) -> FastAPI:
    """Create the FastAPI application bound to local frontend origins and a real EventBus."""

    @asynccontextmanager
    async def _lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
        if app_instance.state.engine is None:
            app_instance.state.engine = get_engine()
            if app_instance.state.event_bus.engine is None:
                app_instance.state.event_bus = EventBus(engine=app_instance.state.engine)
        if app_instance.state.engine is not None:
            _recover_interrupted_runs(app_instance.state.engine, app_instance.state.event_bus)
        yield
        ex = getattr(app_instance.state, "run_executor", None)
        if ex is not None:
            ex.shutdown(wait=True)

    app = FastAPI(title="ModelMedic API", version=__version__, lifespan=_lifespan)
    env_origin = os.getenv("FRONTEND_ORIGIN", "").strip()
    if frontend_origin:
        origins = [o.strip() for o in frontend_origin.split(",") if o.strip()]
    elif env_origin:
        origins = [o.strip() for o in env_origin.split(",") if o.strip()]
    else:
        origins = ["http://localhost:5173", "http://127.0.0.1:5173"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.engine = engine
    app.state.event_bus = event_bus or EventBus(engine=engine)
    app.state.app_settings = app_settings

    @app.exception_handler(Exception)
    async def _safe_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "db_reachable": _check_db_reachable(app.state.engine),
        }

    app.include_router(routes_runs.router)
    app.include_router(routes_analysis.router)
    app.include_router(routes_chooser.router)
    app.include_router(routes_chat.router)
    app.include_router(routes_registry.router)
    return app


app = create_app()
