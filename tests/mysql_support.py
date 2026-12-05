"""Shared MySQL test safety and schema/data cleanup helpers."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url

from modelmedic.db.models import Base


def validate_mysql_test_url(
    mysql_url: str | None,
    runtime_url: str | None = None,
) -> str:
    """Validate `MYSQL_TEST_URL` safety; skip if missing, fail loudly if unsafe."""
    if not mysql_url or not mysql_url.strip():
        pytest.skip("MYSQL_TEST_URL is not set; run scripts\\setup_mysql.ps1 to enable MySQL tests.")

    parsed_test = make_url(mysql_url.strip())
    test_db_name = parsed_test.database or ""
    if not test_db_name.endswith("_test"):
        pytest.fail(
            f"Refusing to run MySQL tests: database name '{test_db_name}' must end with '_test'.",
            pytrace=False,
        )

    if runtime_url and runtime_url.strip():
        try:
            parsed_rt = make_url(runtime_url.strip())
            same_target = (
                parsed_test.host == parsed_rt.host
                and parsed_test.port == parsed_rt.port
                and (parsed_test.database or "") == (parsed_rt.database or "")
            )
        except Exception:
            same_target = mysql_url.strip() == runtime_url.strip()
        if same_target:
            pytest.fail(
                "Refusing to run MySQL tests: MYSQL_TEST_URL points to the runtime DATABASE_URL.",
                pytrace=False,
            )

    return mysql_url.strip()


def drop_all_mysql_tables(engine: Engine) -> None:
    """Drop all ORM tables and Alembic version table with FK checks disabled."""
    with engine.begin() as conn:
        conn.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
        try:
            Base.metadata.drop_all(bind=conn)
            conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
        finally:
            conn.execute(text("SET FOREIGN_KEY_CHECKS = 1"))


def truncate_all_mysql_tables(engine: Engine) -> None:
    """Truncate all application tables in dependency-safe order while keeping schema intact."""
    table_names = [tbl.name for tbl in reversed(Base.metadata.sorted_tables)]
    with engine.begin() as conn:
        conn.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
        try:
            for name in table_names:
                conn.execute(text(f"TRUNCATE TABLE `{name}`"))
        finally:
            conn.execute(text("SET FOREIGN_KEY_CHECKS = 1"))
