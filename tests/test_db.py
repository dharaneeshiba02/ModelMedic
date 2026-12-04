"""Tests for E12: Alembic migrations, SQLAlchemy 2.x models, FK enforcement, and Repository."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from alembic import command
from modelmedic.api.main import create_app
from modelmedic.data.settings_loader import SettingsError, load_app_settings
from modelmedic.db.engine import (
    alembic_safe_url,
    build_alembic_config,
    get_engine,
    get_session,
    redact_db_error,
    redact_db_url,
    resolve_db_url,
)
from modelmedic.db.repository import Repository

EXPECTED_TABLES = {
    "datasets",
    "models",
    "scenarios",
    "runs",
    "steps",
    "benchmark_results",
    "chooser_versions",
    "chat_messages",
    "approvals",
    "audit_log",
}


def _alembic_cfg(db_url: str) -> Config:
    return build_alembic_config(db_url)


def test_alembic_upgrade_downgrade_and_all_tables_exist(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test_mig.db').as_posix()}"
    cfg = _alembic_cfg(db_url)

    command.upgrade(cfg, "head")
    eng = get_engine(db_url=db_url)
    tables_after_up = set(inspect(eng).get_table_names())
    assert EXPECTED_TABLES.issubset(tables_after_up)
    eng.dispose()

    command.downgrade(cfg, "base")
    eng2 = get_engine(db_url=db_url)
    tables_after_down = set(inspect(eng2).get_table_names())
    assert EXPECTED_TABLES.isdisjoint(tables_after_down)
    eng2.dispose()

    command.upgrade(cfg, "head")


def test_foreign_keys_enforced_and_chain_roundtrip(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test_rt.db').as_posix()}"
    command.upgrade(_alembic_cfg(db_url), "head")
    eng = get_engine(db_url=db_url)

    # Foreign key violation must raise IntegrityError
    with pytest.raises(IntegrityError), get_session(engine=eng) as session:
        repo = Repository(session)
        repo.create_run(dataset_id=9999, model_id=9999)

    # Full dataset -> model -> scenario -> run -> step chain + append-only audit_log
    with get_session(engine=eng) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="adult_income",
            source="openml",
            parquet_path="data/adult.parquet",
            row_count=1000,
            col_count=12,
            settings_json={"target_column": "income"},
        )
        mdl = repo.create_model(
            dataset_id=ds.id,
            name="logreg_base",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="models/logreg.joblib",
            library_versions_json={"scikit-learn": "1.9.1"},
        )
        scen = repo.create_scenario(
            dataset_id=ds.id,
            model_id=mdl.id,
            failure_type="subgroup_drop",
            severity=0.3,
            seed=42,
            dataset_rows=1000,
            ground_truth_json={"affected_subgroup": "B"},
        )
        run = repo.create_run(
            dataset_id=ds.id,
            model_id=mdl.id,
            scenario_id=scen.id,
            status="running",
            original_metrics_json={"accuracy": 0.78},
        )
        repo.append_step(
            run_id=run.id,
            seq_no=1,
            agent_name="Inspector",
            event_type="detector_result",
            status_text="Subgroup drop detected",
            payload_json={"severity": 0.42},
            duration_ms=120,
        )
        repo.append_audit_log(
            actor="system",
            action="run_created",
            entity_type="run",
            entity_id=run.id,
            details_json={"topology": "parallel_critic"},
        )
        run_id = run.id
        ds_id = ds.id

    with get_session(engine=eng) as session:
        repo = Repository(session)
        fetched_ds = repo.get_dataset(ds_id)
        fetched_run = repo.get_run(run_id)
        steps = repo.list_steps(run_id)
        audits = repo.list_audit_logs(entity_type="run", entity_id=run_id)

        assert fetched_ds is not None and fetched_ds.name == "adult_income"
        assert fetched_run is not None and fetched_run.status == "running"
        assert len(steps) == 1 and steps[0].agent_name == "Inspector"
        assert len(audits) == 1 and audits[0].action == "run_created"

    eng.dispose()


def test_audit_log_is_append_only_and_missing_db_url_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_methods = [m for m in dir(Repository) if "audit" in m.lower()]
    assert not any(m.startswith(("update_", "delete_", "remove_")) for m in repo_methods)

    for key in ("DATABASE_URL", "DB_URL", "MEMORY_LIMIT_MB", "DATA_DIR", "MLFLOW_URI"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SettingsError, match="DATABASE_URL"):
        resolve_db_url()


def test_runtime_rejects_sqlite_database_url_and_api_startup_requires_mysql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("DATABASE_URL", "DB_URL", "MEMORY_LIMIT_MB", "DATA_DIR", "MLFLOW_URI"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "MEMORY_LIMIT_MB=1024",
                f"DATA_DIR={tmp_path / 'data'}",
                "MLFLOW_URI=./mlruns",
                "DATABASE_URL=sqlite:///./runtime_forbidden.db",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(SettingsError, match="mysql\\+pymysql://"):
        load_app_settings(env_file=env_file)

    with pytest.raises(SettingsError, match="DATABASE_URL"), TestClient(create_app()):
        pass


def test_alembic_config_handles_percent_encoded_password_roundtrip() -> None:
    raw_password = "f@ke%p:ss#w/1"
    encoded_password = quote(raw_password, safe="")
    fake_url = f"mysql+pymysql://fake_user:{encoded_password}@127.0.0.1:3306/fake_db"

    safe_option = alembic_safe_url(fake_url)
    assert "%%" in safe_option

    cfg = _alembic_cfg(fake_url)
    assert cfg.get_main_option("sqlalchemy.url") == fake_url

    eng = get_engine(db_url=fake_url)
    try:
        assert eng.url.password == raw_password
        assert eng.url.render_as_string(hide_password=False) == fake_url
        assert "***" in redact_db_url(fake_url)
        assert encoded_password not in redact_db_url(fake_url)
        assert raw_password not in redact_db_url(fake_url)
    finally:
        eng.dispose()


def test_db_connection_and_alembic_failures_mask_passwords() -> None:
    raw_password = "s3cr3t@%:#/pw"
    encoded_password = quote(raw_password, safe="")
    bad_url = f"mysql+pymysql://fake_user:{encoded_password}@127.0.0.1:1/fake_db?connect_timeout=1"

    leaked_exc = RuntimeError(f"failed for {bad_url} with pw={raw_password}")
    masked_msg = redact_db_error(leaked_exc, bad_url)
    assert "***" in masked_msg
    assert raw_password not in masked_msg
    assert encoded_password not in masked_msg

    cfg = _alembic_cfg(bad_url)
    with pytest.raises(RuntimeError) as exc_info:
        command.upgrade(cfg, "head")
    err_text = str(exc_info.value)
    assert "***" in err_text
    assert raw_password not in err_text
    assert encoded_password not in err_text


@pytest.mark.mysql
def test_mysql_live_migration_optional() -> None:
    mysql_url = os.getenv("MYSQL_TEST_URL")
    if not mysql_url:
        pytest.skip("MYSQL_TEST_URL is not set")
    try:
        cfg = _alembic_cfg(mysql_url)
        command.upgrade(cfg, "head")
        eng = get_engine(db_url=mysql_url)
        try:
            assert EXPECTED_TABLES.issubset(set(inspect(eng).get_table_names()))
        finally:
            eng.dispose()
    except Exception as exc:
        pytest.fail(f"MySQL live migration failed: {redact_db_error(exc, mysql_url)}", pytrace=False)
