"""Alembic environment configured via settings_loader / DATABASE_URL (no hardcoded credentials)."""

from __future__ import annotations

from logging.config import fileConfig

from sqlalchemy import pool

from alembic import context
from modelmedic.db.engine import redact_db_error, redact_db_url, resolve_db_url
from modelmedic.db.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _get_url() -> str:
    explicit = config.get_main_option("sqlalchemy.url")
    if explicit:
        return explicit
    return resolve_db_url()


def run_migrations_offline() -> None:
    url = _get_url()
    try:
        context.configure(
            url=url,
            target_metadata=target_metadata,
            literal_binds=True,
            dialect_opts={"paramstyle": "named"},
        )
        with context.begin_transaction():
            context.run_migrations()
    except Exception as exc:
        raise RuntimeError(
            f"Alembic offline migration failed ({redact_db_url(url)}): {redact_db_error(exc, url)}"
        ) from None


def run_migrations_online() -> None:
    from sqlalchemy import create_engine

    url = _get_url()
    try:
        connectable = create_engine(url, poolclass=pool.NullPool)
        with connectable.connect() as connection:
            context.configure(connection=connection, target_metadata=target_metadata)
            with context.begin_transaction():
                context.run_migrations()
    except Exception as exc:
        raise RuntimeError(
            f"Alembic online migration failed ({redact_db_url(url)}): {redact_db_error(exc, url)}"
        ) from None


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
