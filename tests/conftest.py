"""Pytest configuration and shared fixtures for isolated test runs (including safe MySQL test DB)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from dotenv import dotenv_values
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url

from alembic import command
from modelmedic.db.engine import build_alembic_config, get_engine, redact_db_error
from modelmedic.db.models import Base

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DOTENV_VALUES = dotenv_values(_PROJECT_ROOT / ".env")
if "MYSQL_TEST_URL" not in os.environ and _DOTENV_VALUES.get("MYSQL_TEST_URL"):
    os.environ["MYSQL_TEST_URL"] = str(_DOTENV_VALUES["MYSQL_TEST_URL"])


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


def _drop_all_mysql_tables(engine: Engine) -> None:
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


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own DATA_DIR so persistent VaultAccess ledgers never collide across tests."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))


@pytest.fixture(scope="session")
def mysql_test_url() -> str:
    """Return validated `MYSQL_TEST_URL` or skip cleanly when unconfigured."""
    runtime_url = (
        os.getenv("DATABASE_URL")
        or os.getenv("DB_URL")
        or _DOTENV_VALUES.get("DATABASE_URL")
        or _DOTENV_VALUES.get("DB_URL")
    )
    return validate_mysql_test_url(os.getenv("MYSQL_TEST_URL"), runtime_url)


@pytest.fixture(scope="session")
def mysql_engine(mysql_test_url: str) -> Iterator[Engine]:
    """Session-scoped MySQL 8 test engine with clean Alembic schema before and cleanup after."""
    eng = get_engine(db_url=mysql_test_url)
    try:
        _drop_all_mysql_tables(eng)
        cfg = build_alembic_config(mysql_test_url)
        command.upgrade(cfg, "head")
    except Exception as exc:
        eng.dispose()
        pytest.fail(
            f"MySQL test schema setup failed: {redact_db_error(exc, mysql_test_url)}",
            pytrace=False,
        )

    yield eng

    try:
        _drop_all_mysql_tables(eng)
    finally:
        eng.dispose()


@pytest.fixture()
def mysql_clean_engine(mysql_engine: Engine) -> Engine:
    """Truncate all tables before each MySQL test for fast per-test isolation."""
    truncate_all_mysql_tables(mysql_engine)
    return mysql_engine
