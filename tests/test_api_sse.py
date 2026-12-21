"""Tests for F13: FastAPI /health, 501 stubs, real-event SSE, Last-Event-ID, CORS, and vault safety."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from alembic import command
from modelmedic import __version__
from modelmedic.api.event_bus import EventBus
from modelmedic.api.main import create_app
from modelmedic.baseline.trainer import train_baseline
from modelmedic.data.io import ingest_to_parquet
from modelmedic.data.splits import create_four_way_split
from modelmedic.db.engine import build_alembic_config, get_engine, get_session
from modelmedic.db.repository import Repository
from modelmedic.types import DatasetSettings, RunEventType, TaskType


def _migrated_engine(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    cfg = build_alembic_config(db_url)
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
    ("method", "path", "payload"),
    [
        ("GET", "/api/scenarios", None),
        ("POST", "/api/runs", {"scenario_id": "nonexistent_sc"}),
        ("GET", "/api/runs", None),
        ("GET", "/api/runs/999/summary", None),
        ("POST", "/api/runs/999/approve", {"reviewer": "r"}),
        ("GET", "/api/runs/999/export", None),
        ("GET", "/api/runs/999/detectors", None),
        ("GET", "/api/runs/999/diagnostics", None),
        ("GET", "/api/runs/999/groups", None),
        ("GET", "/api/runs/999/repairs", None),
        ("GET", "/api/chooser/compare", None),
        ("GET", "/api/benchmark/results", None),
        ("GET", "/api/benchmark/scaling", None),
        ("POST", "/api/runs/999/chat", {"question": "hi"}),
        ("GET", "/api/runs/999/chat", None),
        ("GET", "/api/registry/models", None),
        ("POST", "/api/registry/models", {"name": "m1", "model_family": "sklearn", "adapter_level": "refittable", "artifact_path": "m1.joblib"}),
        ("GET", "/api/settings/llm", None),
        ("PUT", "/api/settings/llm", {"llm_provider": "fake"}),
    ],
)
def test_m3_routes_replaced_stubs(
    tmp_path: Path, method: str, path: str, payload: dict[str, object] | None
) -> None:
    eng = _migrated_engine(tmp_path)
    client = TestClient(create_app(engine=eng))
    res = client.request(method, path, json=payload)
    assert res.status_code != 501
    assert res.status_code in {200, 201, 404}
    eng.dispose()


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


def test_cors_default_origins_comma_json_and_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_origins = ["http://127.0.0.1:5173", "http://localhost:5173"]
    configs = [
        None,
        "http://localhost:5173/ , http://127.0.0.1:5173/",
        json.dumps(["http://localhost:5173", "http://127.0.0.1:5173"]),
    ]
    for env_val in configs:
        if env_val is None:
            monkeypatch.delenv("FRONTEND_ORIGIN", raising=False)
        else:
            monkeypatch.setenv("FRONTEND_ORIGIN", env_val)

        client = TestClient(create_app())
        for origin in expected_origins:
            get_res = client.get("/api/scenarios", headers={"Origin": origin})
            assert get_res.status_code == 200
            assert get_res.headers.get("access-control-allow-origin") == origin
            assert get_res.headers.get("access-control-allow-credentials") is None

            opt_res = client.options(
                "/api/scenarios",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert opt_res.status_code == 200
            assert opt_res.headers.get("access-control-allow-origin") == origin
            assert opt_res.headers.get("access-control-allow-credentials") is None

    # Wildcard '*' is never accepted; falls back to explicit local origins
    monkeypatch.setenv("FRONTEND_ORIGIN", "*")
    wildcard_client = TestClient(create_app())
    evil = wildcard_client.get("/api/scenarios", headers={"Origin": "https://evil.example.com"})
    assert evil.headers.get("access-control-allow-origin") is None
    local_ok = wildcard_client.get("/api/scenarios", headers={"Origin": "http://127.0.0.1:5173"})
    assert local_ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"


def test_repeated_start_run_same_scenario_reuses_dataset_and_succeeds(tmp_path: Path) -> None:
    from modelmedic.data.settings_loader import AppSettings

    eng = _migrated_engine(tmp_path)
    app_settings = AppSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        memory_limit_mb=4096,
        mlflow_uri="sqlite:///mlruns.db",
        database_url="mysql+pymysql://u:p@localhost:3306/db_test",
    )
    app = create_app(engine=eng, app_settings=app_settings)
    run_ids: list[int] = []
    with (
        patch("modelmedic.api.routes_runs._get_executor", return_value=MagicMock()),
        TestClient(app) as client,
    ):
        bodies = [
            {"scenario_id": "demo_noisy_labels_large", "topology": "sequential_6"},
            {"scenario_id": "demo_noisy_labels_large", "topology": "sequential_6", "seed": 42},
            {"scenario_id": "demo_noisy_labels_large", "topology": "plain_loop", "seed": 0},
            {"scenario_id": "demo_noisy_labels_large", "topology": "parallel_critic", "seed": None},
        ]
        for body in bodies:
            res = client.post("/api/runs", json=body)
            assert res.status_code == 202, res.text
            run_ids.append(res.json()["run_id"])
    assert len(set(run_ids)) == len(bodies)
    eng.dispose()


def test_unhandled_500_logs_traceback_and_returns_generic_detail(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    eng = _migrated_engine(tmp_path)
    app = create_app(engine=eng)
    api_logger = logging.getLogger("modelmedic.api.main")
    api_logger.addHandler(caplog.handler)
    try:
        with (
            caplog.at_level(logging.ERROR, logger="modelmedic.api.main"),
            patch(
                "modelmedic.api.routes_runs.Repository.get_or_create_dataset",
                side_effect=RuntimeError("boom synthetic failure"),
            ),
            TestClient(app, raise_server_exceptions=False) as client,
        ):
            res = client.post(
                "/api/runs",
                json={"scenario_id": "demo_noisy_labels", "topology": "sequential_6", "seed": 42},
            )
    finally:
        api_logger.removeHandler(caplog.handler)
    assert res.status_code == 500
    assert res.json() == {"detail": "Internal server error."}
    assert "boom synthetic failure" not in res.text
    assert "Traceback" not in res.text
    assert "Unhandled exception on POST /api/runs" in caplog.text
    assert "RuntimeError: boom synthetic failure" in caplog.text
    eng.dispose()


def test_approval_status_display_status_and_409_repeat(tmp_path: Path) -> None:
    from modelmedic.types import (
        ConfidenceInterval,
        PipelineResult,
        PipelineStatus,
        VerificationResult,
    )

    eng = _migrated_engine(tmp_path)
    with get_session(engine=eng) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="approval_test_ds",
            source="sklearn",
            parquet_path="approval.parquet",
            row_count=100,
            col_count=4,
            settings_json={},
        )
        mdl = repo.create_model(
            name="approval_test_mdl",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="approval.joblib",
            library_versions_json={},
            dataset_id=ds.id,
        )
        r_na = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="no_safe_repair")
        r_app = repo.create_run(
            dataset_id=ds.id, model_id=mdl.id, status="awaiting_approval"
        )
        r_rej = repo.create_run(
            dataset_id=ds.id, model_id=mdl.id, status="awaiting_approval"
        )
        for run_obj in (r_app, r_rej):
            vr = VerificationResult(
                accepted=True,
                reason="Original verifier reason kept verbatim",
                targeted_gain=0.11,
                harm_elsewhere=0.0,
                confidence_interval=ConfidenceInterval(lower=0.03, upper=0.19, level=0.95),
                thresholds_used={},
                run_id=str(run_obj.id),
                vault_before={"group:grp=B:accuracy": 0.6},
                vault_after={"group:grp=B:accuracy": 0.71},
            )
            pr = PipelineResult(
                run_id=str(run_obj.id),
                status=PipelineStatus.ACCEPTED_AWAITING_APPROVAL,
                findings=[],
                diagnosis_summary={},
                attempts=[],
                submitted_candidate_id="group_balance_oversample",
                verification_result=vr,
                stop_reason="Accepted",
                total_time_sec=1.2,
                chooser_used="fixed_playbook",
            )
            run_obj.accepted_repair = "group_balance_oversample"
            run_obj.final_metrics_json = {"_pipeline_result": pr.model_dump(mode="json")}
        na_id, app_id, rej_id = r_na.id, r_app.id, r_rej.id

    with TestClient(create_app(engine=eng)) as client:
        # 1. not_applicable
        na = client.get(f"/api/runs/{na_id}").json()
        assert na["approval"] == {
            "decision": "not_applicable",
            "decided_at": None,
            "reviewer": None,
            "notes": None,
        }
        assert na["changes"]["display_status"] == "no_safe_repair"

        # 2. pending
        pend = client.get(f"/api/runs/{app_id}/summary").json()
        assert pend["approval"]["decision"] == "pending"
        assert pend["approval"]["decided_at"] is None
        assert pend["changes"]["display_status"] == "Accepted, awaiting approval"
        assert pend["verification_result"]["reason"] == "Original verifier reason kept verbatim"

        # 3. approve -> completed + persisted approval + unchanged verification_result.reason
        res_a = client.post(
            f"/api/runs/{app_id}/approve",
            json={"reviewer": "alice", "notes": "looks solid"},
        )
        assert res_a.status_code == 200
        det_a = client.get(f"/api/runs/{app_id}").json()
        assert det_a["status"] == "completed"
        assert det_a["approval"]["decision"] == "approved"
        assert det_a["approval"]["reviewer"] == "alice"
        assert det_a["approval"]["notes"] == "looks solid"
        assert det_a["approval"]["decided_at"] is not None
        assert det_a["changes"]["display_status"] == "Accepted and approved"
        assert det_a["verification_result"]["reason"] == "Original verifier reason kept verbatim"

        # 4. repeated approve or reject -> 409
        rep_a = client.post(f"/api/runs/{app_id}/approve", json={"reviewer": "bob"})
        assert rep_a.status_code == 409
        assert "already has a recorded decision" in rep_a.json()["detail"]
        rep_r = client.post(f"/api/runs/{app_id}/reject", json={"reviewer": "bob"})
        assert rep_r.status_code == 409
        assert "already has a recorded decision" in rep_r.json()["detail"]

        # 5. reject -> no_safe_repair + display_status
        res_r = client.post(
            f"/api/runs/{rej_id}/reject",
            json={"reviewer": "carol", "notes": "needs more samples"},
        )
        assert res_r.status_code == 200
        det_r = client.get(f"/api/runs/{rej_id}").json()
        assert det_r["status"] == "no_safe_repair"
        assert det_r["approval"]["decision"] == "rejected"
        assert det_r["approval"]["reviewer"] == "carol"
        assert det_r["changes"]["display_status"] == "Accepted but rejected by reviewer"

        # 6. list response includes approval for every item
        lst = client.get("/api/runs").json()["items"]
        by_id = {it["run_id"]: it["approval"]["decision"] for it in lst}
        assert by_id[na_id] == "not_applicable"
        assert by_id[app_id] == "approved"
        assert by_id[rej_id] == "rejected"
    eng.dispose()


def test_run_overview_and_leakage_safety(tmp_path: Path) -> None:
    from modelmedic.types import (
        ConfidenceInterval,
        FailureType,
        Finding,
        PipelineResult,
        PipelineStatus,
        VerificationResult,
    )

    eng = _migrated_engine(tmp_path)
    with get_session(engine=eng) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="demo::demo_noisy_labels_large",
            source="sklearn",
            parquet_path="demo/demo_noisy_labels_large.parquet",
            row_count=4000,
            col_count=4,
            settings_json={"target_column": "target", "sensitive_columns": ["grp"]},
        )
        mdl = repo.create_model(
            name="demo::logreg",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="demo/demo_noisy_labels_large_logreg.joblib",
            library_versions_json={},
            dataset_id=ds.id,
        )
        run_obj = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="awaiting_approval")
        finding = Finding(
            failure_type=FailureType.NOISY_LABELS,
            affected_group="grp=B",
            affected_columns=["f1"],
            evidence_numbers={"estimated_noise_rate": 0.25},
            severity=0.4,
            sample_size=200,
            confidence_interval=ConfidenceInterval(lower=0.15, upper=0.35, level=0.95),
            suspect_row_ids=list(range(100, 125)),
        )
        vr = VerificationResult(
            accepted=True,
            reason="Accepted",
            targeted_gain=0.12,
            harm_elsewhere=0.0,
            confidence_interval=ConfidenceInterval(lower=0.04, upper=0.2, level=0.95),
            thresholds_used={"min_gain_margin": 0.01},
            run_id=str(run_obj.id),
            vault_before={"group:grp=B:accuracy": 0.62},
            vault_after={"group:grp=B:accuracy": 0.74},
        )
        pr = PipelineResult(
            run_id=str(run_obj.id),
            status=PipelineStatus.ACCEPTED_AWAITING_APPROVAL,
            findings=[finding],
            diagnosis_summary={"top_features": ["f1", "f2"]},
            attempts=[],
            submitted_candidate_id="cleanlab_retrain",
            verification_result=vr,
            stop_reason="Accepted",
            total_time_sec=1.5,
            chooser_used="fixed_playbook",
        )
        run_obj.final_metrics_json = {"_pipeline_result": pr.model_dump(mode="json")}
        rid = run_obj.id

    with TestClient(create_app(engine=eng)) as client:
        res = client.get(f"/api/runs/{rid}/overview")
        assert res.status_code == 200
        body = res.json()
        assert body["run_id"] == rid
        assert body["scenario_id"] == "demo_noisy_labels_large"
        assert sum(body["split_sizes"].values()) == 4000
        assert body["split_sizes_exact"] is False
        assert body["noise_rate_estimate"] == 0.25
        assert body["suspect_rows_count"] == 25
        assert len(body["suspect_row_ids_preview"]) == 10
        assert body["top_features"] == ["f1", "f2"]
        # Ensure no raw vault row payload or secrets leak
        raw_text = res.text.lower()
        assert "vault_idx" not in raw_text
        assert "database_url" not in raw_text
        assert "api_key" not in raw_text
    eng.dispose()


def test_template_explanation_routes_by_intent() -> None:
    from modelmedic.llm.grounding import EvidenceBlock, render_template_explanation

    ev = EvidenceBlock(
        run_id="9",
        status="awaiting_approval",
        findings=["noisy_labels (severity=0.40)"],
        diagnosis_summary="primary=noisy_labels",
        submitted_repair="cleanlab_retrain",
        targeted_gain=0.12,
        ci_low=0.04,
        ci_high=0.2,
        harm_elsewhere=0.0,
        verification_reason="Gain exceeded margin",
    )
    assert "Gain exceeded margin" in render_template_explanation(ev, "Why was it accepted?")
    assert "cleanlab_retrain" in render_template_explanation(ev, "Which repair was tried?")
    assert "harm_elsewhere: 0.0000" in render_template_explanation(ev, "Was any group harmed?")
    assert "+0.1200" in render_template_explanation(ev, "How much better is it?")
    assert "Inspector" in render_template_explanation(ev, "Which agents ran?")
    assert "Raw holdout rows are never exposed" in render_template_explanation(ev, "What data was used?")
    assert "noisy_labels" in render_template_explanation(ev, "What was wrong with the model?")
    assert "I can only answer about this run's evidence" in render_template_explanation(
        ev, "What is the weather in Tokyo?"
    )
