"""FastAPI application factory, /health endpoint, and strict local CORS."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Engine, text

from modelmedic import __version__
from modelmedic.api import (
    routes_analysis,
    routes_chat,
    routes_chooser,
    routes_registry,
    routes_runs,
)
from modelmedic.api.event_bus import EventBus
from modelmedic.db.engine import get_engine


def _check_db_reachable(engine: Engine | None) -> bool:
    if engine is None:
        return False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def create_app(
    engine: Engine | None = None,
    event_bus: EventBus | None = None,
    frontend_origin: str | None = None,
) -> FastAPI:
    """Create the FastAPI application bound to a local frontend origin and real EventBus."""

    @asynccontextmanager
    async def _lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
        if app_instance.state.engine is None:
            app_instance.state.engine = get_engine()
            if app_instance.state.event_bus.engine is None:
                app_instance.state.event_bus = EventBus(engine=app_instance.state.engine)
        yield

    app = FastAPI(title="ModelMedic API", version=__version__, lifespan=_lifespan)
    origin = frontend_origin or os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.engine = engine
    app.state.event_bus = event_bus or EventBus(engine=engine)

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
