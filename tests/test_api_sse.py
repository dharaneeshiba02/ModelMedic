"""Tests for F13: FastAPI /health, 501 stubs, real-event SSE, Last-Event-ID, CORS, and vault safety."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient

from alembic import command
from modelmedic import __version__
from modelmedic.api.event_bus import EventBus
from modelmedic.api.main import create_app
from modelmedic.baseline.trainer import train_baseline
from modelmedic.data.io import ingest_to_parquet
from modelmedic.data.splits import create_four_way_split
from modelmedic.db.engine import get_engine, get_session
from modelmedic.db.repository import Repository
from modelmedic.types import DatasetSettings, RunEventType, TaskType


def _migrated_engine(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    root = Path(__file__).resolve().parents[1]
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    return get_engine(db_url=db_url)


def test_health_endpoint_with_and_without_db(tmp_path: Path) -> None:
    app_no_db = create_app(engine=None)
    res_no_db = TestClient(app_no_db).get("/health")
    assert res_no_db.status_code == 200
    assert res_no_db.json() == {"status": "ok", "version": __version__, "db_reachable": False}

    eng = _migrated_engine(tmp_path)
    app_db = create_app(engine=eng)
    res_db = TestClient(app_db).get("/health")
    assert res_db.status_code == 200
    assert res_db.json() == {"status": "ok", "version": __version__, "db_reachable": True}
    eng.dispose()


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/runs"),
        ("GET", "/api/runs"),
        ("GET", "/api/runs/1/summary"),
        ("POST", "/api/runs/1/approve"),
        ("GET", "/api/runs/1/export"),
        ("GET", "/api/runs/1/detectors"),
        ("GET", "/api/runs/1/diagnostics"),
        ("GET", "/api/runs/1/groups"),
        ("GET", "/api/runs/1/repairs"),
        ("GET", "/api/chooser/compare"),
        ("GET", "/api/benchmark/results"),
        ("GET", "/api/benchmark/scaling"),
        ("POST", "/api/runs/1/chat"),
        ("GET", "/api/runs/1/chat"),
        ("GET", "/api/registry/models"),
        ("POST", "/api/registry/models"),
        ("GET", "/api/settings/llm"),
        ("PUT", "/api/settings/llm"),
    ],
)
def test_m1_stubs_return_501(method: str, path: str) -> None:
    client = TestClient(create_app())
    res = client.request(method, path)
    assert res.status_code == 501
    assert "not implemented in M1" in res.json()["detail"]


def test_sse_delivers_real_events_and_reconnect_replays_missed(tmp_path: Path) -> None:
    eng = _migrated_engine(tmp_path)
    bus = EventBus(engine=eng)

    with get_session(engine=eng) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="synth_api",
            source="upload",
            parquet_path="synth.parquet",
            row_count=120,
            col_count=3,
            settings_json={"target_column": "target"},
        )
        mdl = repo.create_model(
            dataset_id=ds.id,
            name="logreg",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="logreg.joblib",
            library_versions_json={"scikit-learn": "1.9.1"},
        )
        run = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="running")
        run_id = run.id

    # Run real work: split + baseline trainer, emitting real events to the EventBus
    rng = np.random.default_rng(1)
    df = pl.DataFrame(
        {"x0": rng.normal(size=120), "x1": rng.normal(size=120), "target": rng.integers(0, 2, size=120)}
    )
    raw_pq = tmp_path / "raw.parquet"
    df.write_parquet(raw_pq)
    settings = DatasetSettings(target_column="target", task_type=TaskType.CLASSIFICATION)
    pq_path, _ = ingest_to_parquet(raw_pq, tmp_path / "ingested", settings=settings)

    bus.emit(run_id, "System", RunEventType.RUN_STARTED, "Split & baseline started")
    manifest = create_four_way_split(pq_path, settings, tmp_path / "splits", seed=42)
    bus.emit(
        run_id,
        "System",
        RunEventType.DETECTOR_RESULT,
        "4-way split created",
        progress={"current": 1, "total": 2},
        payload={"train_rows": manifest.row_counts["train"]},
    )
    baseline = train_baseline(
        manifest,
        settings,
        out_dir=tmp_path / "models",
        mlflow_uri=tmp_path / "mlruns",
        seed=42,
    )
    bus.emit(
        run_id,
        "System",
        RunEventType.RUN_FINISHED,
        "Baseline training finished",
        progress={"current": 2, "total": 2},
        payload={"logreg_acc": baseline.models["logistic_regression"].accuracy},
    )

    client = TestClient(create_app(engine=eng, event_bus=bus))

    # Full stream delivers all 3 real events
    res_all = client.get(f"/api/runs/{run_id}/events")
    assert res_all.status_code == 200
    data_lines = [line for line in res_all.text.splitlines() if line.startswith("data: ")]
    assert len(data_lines) == 3
    parsed = [json.loads(line.removeprefix("data: ")) for line in data_lines]
    assert [ev["seq_no"] for ev in parsed] == [1, 2, 3]
    assert parsed[0]["event_type"] == "run_started"
    assert parsed[2]["event_type"] == "run_finished"

    # Reconnect with Last-Event-ID: 1 replays only events 2 and 3
    res_replay = client.get(f"/api/runs/{run_id}/events", headers={"Last-Event-ID": "1"})
    assert res_replay.status_code == 200
    replay_lines = [line for line in res_replay.text.splitlines() if line.startswith("data: ")]
    assert len(replay_lines) == 2
    assert [json.loads(ln.removeprefix("data: "))["seq_no"] for ln in replay_lines] == [2, 3]

    # Verify steps persisted in DB
    with get_session(engine=eng) as session:
        steps = Repository(session).list_steps(run_id)
        assert len(steps) == 3

    eng.dispose()


def test_cors_and_api_security_boundaries() -> None:
    client = TestClient(create_app(frontend_origin="http://localhost:5173"))

    ok = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

    rejected = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert rejected.headers.get("access-control-allow-origin") is None

    # No API file references VAULT or trust_pickle
    api_dir = Path(__file__).resolve().parents[1] / "src" / "modelmedic" / "api"
    for py_file in api_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "SplitName.VAULT" not in src
        assert "vault_idx_path" not in src
        assert "VaultAccess" not in src
        assert "trust_pickle" not in src
