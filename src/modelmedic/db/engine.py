"""SQLAlchemy 2.x engine and session helpers configured via settings_loader."""

from __future__ import annotations

import re
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from modelmedic.data.settings_loader import AppSettings, SettingsError, load_app_settings

if TYPE_CHECKING:
    from alembic.config import Config

_URL_PW_RE = re.compile(r"://([^:/@]+):([^@]+)@")


def alembic_safe_url(url: str) -> str:
    """Escape `%` for Alembic ConfigParser (`set_main_option`) while preserving SQLAlchemy URL."""
    return url.replace("%", "%%")


def build_alembic_config(db_url: str, root: Path | None = None) -> Config:
    """Build an Alembic Config with percent-encoded DB URLs safely escaped for configparser."""
    from alembic.config import Config

    repo_root = root if root is not None else Path(__file__).resolve().parents[3]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(repo_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", alembic_safe_url(db_url))
    return cfg


def redact_db_url(url: str) -> str:
    """Return a database URL string with any password replaced by `***`."""
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return _URL_PW_RE.sub(r"://\1:***@", url)


def redact_db_error(exc: BaseException, url: str) -> str:
    """Mask database passwords and raw URL credentials inside an exception message."""
    text = str(exc)
    masked_url = redact_db_url(url)
    candidates: set[str] = {url}

    try:
        parsed = make_url(url)
        candidates.add(parsed.render_as_string(hide_password=False))
        if parsed.password:
            candidates.add(parsed.password)
            candidates.add(unquote(parsed.password))
            candidates.add(quote(parsed.password, safe=""))
    except Exception:
        pass

    match = _URL_PW_RE.search(url)
    if match:
        candidates.add(match.group(2))

    # Replace full URLs before standalone password tokens so credentials don't leak in substrings.
    if url in text:
        text = text.replace(url, masked_url)
    for token in sorted((c for c in candidates if c and c != url), key=len, reverse=True):
        text = text.replace(token, masked_url if "://" in token else "***")
    return _URL_PW_RE.sub(r"://\1:***@", text)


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

    try:
        engine = create_engine(url, **kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Database engine setup failed ({redact_db_url(url)}): {redact_db_error(exc, url)}"
        ) from None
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
