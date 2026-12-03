"""SQLAlchemy 2.x engine and session helpers configured via settings_loader."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from modelmedic.data.settings_loader import AppSettings, SettingsError, load_app_settings


def resolve_db_url(db_url: str | None = None, settings: AppSettings | None = None) -> str:
    """Resolve database URL; runtime (db_url=None) requires a MySQL DATABASE_URL in .env."""
    if db_url is not None:
        cleaned = db_url.strip()
        if not cleaned:
            raise SettingsError("DATABASE_URL / db_url must not be empty.")
        return cleaned
    loaded = settings if settings is not None else load_app_settings()
    url = loaded.database_url.get_secret_value().strip()
    if not url.startswith("mysql+pymysql://"):
        raise SettingsError(
            "DATABASE_URL must be a MySQL URL starting with 'mysql+pymysql://'. "
            "Set DATABASE_URL in .env."
        )
    return url


def get_engine(db_url: str | None = None, settings: AppSettings | None = None) -> Engine:
    """Create a SQLAlchemy 2.x Engine for MySQL 8 (pooled) or SQLite (with FK enforcement)."""
    url = resolve_db_url(db_url=db_url, settings=settings)
    is_sqlite = url.startswith("sqlite")

    kwargs: dict[str, Any] = {"pool_pre_ping": True, "future": True}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 10
        kwargs["pool_recycle"] = 1800

    engine = create_engine(url, **kwargs)
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


@contextmanager
def get_session(
    engine: Engine | None = None,
    db_url: str | None = None,
    settings: AppSettings | None = None,
) -> Generator[Session]:
    """Yield a transactional SQLAlchemy Session, committing on exit or rolling back on error."""
    eng = engine if engine is not None else get_engine(db_url=db_url, settings=settings)
    factory = sessionmaker(bind=eng, autoflush=False, expire_on_commit=False)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
