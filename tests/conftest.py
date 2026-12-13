"""Pytest configuration and shared fixtures for isolated test runs (including safe MySQL test DB)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from dotenv import dotenv_values
from mysql_support import (
    drop_all_mysql_tables,
    truncate_all_mysql_tables,
    validate_mysql_test_url,
)
from sqlalchemy import Engine

from alembic import command
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import build_alembic_config, get_engine, redact_db_error

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PROTECTED_LEGACY_DIRS: tuple[str, ...] = (
    "benchmarks",
    "chooser_versions",
    ".benchmark_work",
    "repairs",
    "reports",
)


def _snapshot_protected_data(
    project_root: Path = _PROJECT_ROOT, *, include_hashes: bool = False
) -> dict[str, tuple[int, int, str]]:
    """Snapshot protected real data/ paths (excluding data/calibration_runs)."""
    data_root = project_root / "data"
    if not data_root.exists():
        return {}
    snap: dict[str, tuple[int, int, str]] = {}

    def _record(file_path: Path) -> None:
        if not file_path.is_file():
            return
        st = file_path.stat()
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest() if include_hashes else ""
        snap[file_path.relative_to(data_root).as_posix()] = (st.st_size, st.st_mtime_ns, digest)

    # 1. Real vault_ledger.db (+ SQLite sidecars) and all top-level legacy data/ files
    for child in data_root.iterdir():
        if child.is_file():
            _record(child)
        elif child.is_dir() and (
            child.name in _PROTECTED_LEGACY_DIRS or child.name.startswith(".grid_work_")
        ):
            for nested in child.rglob("*"):
                if child.name == "benchmarks" and nested.suffix.lower() in {".log", ".txt"}:
                    continue
                _record(nested)
    return snap


def _assert_protected_data_unchanged(
    before: dict[str, tuple[int, int, str]],
    after: dict[str, tuple[int, int, str]],
    *,
    scope_label: str,
) -> None:
    if before == after:
        return
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(k for k in (set(before) & set(after)) if before[k] != after[k])
    raise AssertionError(
        f"Test/session ({scope_label}) mutated protected real data/ artifacts: "
        f"added={added}, modified={modified}, removed={removed}"
    )
_DOTENV_VALUES = dotenv_values(_PROJECT_ROOT / ".env")
if "MYSQL_TEST_URL" not in os.environ and _DOTENV_VALUES.get("MYSQL_TEST_URL"):
    os.environ["MYSQL_TEST_URL"] = str(_DOTENV_VALUES["MYSQL_TEST_URL"])


@pytest.fixture(autouse=True)
def _hermetic_app_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove AppSettings env vars so unit tests never inherit .env or parent shell overrides."""
    keys: set[str] = {
        "DB_URL",
        "DATABASE_URL",
        "MLFLOW_ALLOW_FILE_STORE",
        "GROQ_API_KEY",
        "GOOGLE_AI_STUDIO_API_KEY",
        "NVIDIA_NIM_API_KEY",
        "DEEPSEEK_API_KEY",
    }
    for name, field in AppSettings.model_fields.items():
        keys.add(name.upper())
        if isinstance(field.alias, str) and field.alias:
            keys.add(field.alias.upper())
    for k in keys:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True, scope="session")
def _guard_real_data_session() -> Iterator[None]:
    """Fail if the pytest session creates, modifies, or deletes protected real data/ outputs."""
    before = _snapshot_protected_data(_PROJECT_ROOT, include_hashes=True)
    yield
    after = _snapshot_protected_data(_PROJECT_ROOT, include_hashes=True)
    _assert_protected_data_unchanged(before, after, scope_label="session")


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[None]:
    """Give each test its own DATA_DIR and verify it leaves protected real data/ files untouched."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    before = _snapshot_protected_data(_PROJECT_ROOT, include_hashes=False)
    yield
    after = _snapshot_protected_data(_PROJECT_ROOT, include_hashes=False)
    _assert_protected_data_unchanged(before, after, scope_label=request.node.nodeid)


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
        drop_all_mysql_tables(eng)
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
        drop_all_mysql_tables(eng)
    finally:
        eng.dispose()


@pytest.fixture()
def mysql_clean_engine(mysql_engine: Engine) -> Engine:
    """Truncate all tables before each MySQL test for fast per-test isolation."""
    truncate_all_mysql_tables(mysql_engine)
    return mysql_engine
