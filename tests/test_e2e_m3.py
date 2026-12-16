"""Fast hermetic E2E API tests for M3-C (routes, SSE/poll parity, chat, approval, leakage, MySQL)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from alembic import command
from modelmedic.api.event_bus import EventBus
from modelmedic.api.main import create_app
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import build_alembic_config, get_engine, get_session
from modelmedic.db.repository import Repository
from modelmedic.types import RunEventType


def _test_app_and_engine(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'e2e_m3.db').as_posix()}"
    cfg = build_alembic_config(db_url)
    command.upgrade(cfg, "head")
    eng = get_engine(db_url=db_url)
    app_settings = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data",
        memory_limit_mb=512,
        mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        DATABASE_URL="mysql+pymysql://test:secret_pw_123@localhost:3306/modelmedic",
        llm_provider="fake",
        llm_enabled=False,
        llm_api_key="sk-secret-api-key-99999",  # type: ignore[arg-type]
        chooser_policy="fixed_playbook",
        chooser_max_attempts=1,
        verifier_bootstrap_resamples=30,
    )
    app = create_app(engine=eng, app_settings=app_settings)
    return app, eng


def _wait_for_run_finish(client: TestClient, run_id: int, timeout_sec: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        res = client.get(f"/api/runs/{run_id}")
        assert res.status_code == 200
        data = res.json()
        if data["status"] not in {"queued", "running"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"Run {run_id} did not finish within {timeout_sec}s")


def test_e2e_start_run_events_poll_sse_chat_and_leakage(tmp_path: Path) -> None:
    app, eng = _test_app_and_engine(tmp_path)
    with TestClient(app) as client:
        # 1. Scenarios & registry & settings
        sc_res = client.get("/api/scenarios")
        assert sc_res.status_code == 200
        assert sc_res.json()["total"] >= 4

        reg_post = client.post(
            "/api/registry/models",
            json={
                "name": "demo_logreg",
                "model_family": "sklearn",
                "adapter_level": "refittable",
                "task_type": "classification",
                "artifact_path": "demo/logreg.joblib",
            },
        )
        assert reg_post.status_code == 201
        assert client.get("/api/registry/models").status_code == 200
        llm_get = client.get("/api/settings/llm")
        assert llm_get.status_code == 200
        assert "sk-secret-api-key-99999" not in llm_get.text

        # 2. Start run (202 immediate) -> wait for completion
        start_res = client.post(
            "/api/runs",
            json={"scenario_id": "demo_clean_control", "topology": "sequential_6", "seed": 42},
        )
        assert start_res.status_code == 202
        run_id = start_res.json()["run_id"]
        assert start_res.json()["status"] == "queued"

        detail = _wait_for_run_finish(client, run_id)
        assert detail["status"] in {"completed", "no_safe_repair", "awaiting_approval"}

        # 3. Poll vs SSE Last-Event-ID parity
        poll_all = client.get(f"/api/runs/{run_id}/events/poll", params={"after_seq": 0})
        assert poll_all.status_code == 200
        poll_events = poll_all.json()["events"]
        assert len(poll_events) >= 2
        assert poll_all.json()["closed"] is True

        with client.stream("GET", f"/api/runs/{run_id}/events", headers={"Last-Event-ID": "1"}) as sse_res:
            assert sse_res.status_code == 200
            sse_payloads = [
                json.loads(line[6:])
                for line in sse_res.iter_lines()
                if line.startswith("data: ")
            ]
        poll_after_1 = client.get(f"/api/runs/{run_id}/events/poll", params={"after_seq": 1}).json()["events"]
        assert [e["seq_no"] for e in sse_payloads] == [e["seq_no"] for e in poll_after_1]
        assert [e["status_text"] for e in sse_payloads] == [e["status_text"] for e in poll_after_1]

        # 4. Analysis, chooser, runs list, export, registry, and settings leakage checks
        def _assert_no_leaks(blob: str, label: str) -> None:
            for forbidden in (
                "sk-secret-api-key-99999",
                "secret_pw_123",
                "mysql+pymysql://",
                "Traceback",
                "_mm_row_id",
                "vault_idx_path",
                "SplitName.VAULT",
                str(tmp_path),
                tmp_path.as_posix(),
                "C:\\",
                "D:\\",
            ):
                assert forbidden not in blob, f"Leak {forbidden!r} in {label}"

        for ep in (
            "/api/runs",
            f"/api/runs/{run_id}/summary",
            f"/api/runs/{run_id}/detectors",
            f"/api/runs/{run_id}/diagnostics",
            f"/api/runs/{run_id}/groups",
            f"/api/runs/{run_id}/repairs",
            f"/api/runs/{run_id}/export",
            "/api/chooser/compare",
            "/api/benchmark/results",
            "/api/benchmark/scaling",
            "/api/registry/models",
            "/api/settings/llm",
            f"/api/runs/{run_id}/events/poll?after_seq=0",
        ):
            r = client.get(ep)
            assert r.status_code == 200, f"{ep} -> {r.status_code}"
            _assert_no_leaks(r.text, ep)

        # 5. Grounded chat persisted + number checker fallback + leakage check
        app.state.fake_chat_response = "Accuracy jumped 99.9%."
        chat_bad = client.post(f"/api/runs/{run_id}/chat", json={"question": "What happened?"})
        assert chat_bad.status_code == 200
        assert chat_bad.json()["fallback_used"] is True
        assert chat_bad.json()["numbers_verified"] is False
        _assert_no_leaks(chat_bad.text, "POST /chat bad")

        app.state.fake_chat_response = f"Run {run_id} finished cleanly."
        chat_good = client.post(f"/api/runs/{run_id}/chat", json={"question": "Confirm status"})
        assert chat_good.status_code == 200
        assert chat_good.json()["fallback_used"] is False
        assert chat_good.json()["numbers_verified"] is True
        _assert_no_leaks(chat_good.text, "POST /chat good")

        hist = client.get(f"/api/runs/{run_id}/chat")
        assert hist.status_code == 200
        assert hist.json()["total"] == 4
        _assert_no_leaks(hist.text, "GET /chat")

        # 6. Approve/reject blocked when not awaiting_approval
        bad_app = client.post(
            f"/api/runs/{run_id}/approve",
            json={"reviewer": "alice", "notes": "try approve"},
        )
        assert bad_app.status_code == 409
    eng.dispose()


def test_chat_409_while_running_rate_limit_and_approval_state_gate(tmp_path: Path) -> None:
    app, eng = _test_app_and_engine(tmp_path)
    bus = EventBus(engine=eng)
    app.state.event_bus = bus

    with get_session(engine=eng) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="ds_gate",
            source="sklearn",
            parquet_path="ds.parquet",
            row_count=100,
            col_count=3,
            settings_json={},
        )
        mdl = repo.create_model(
            dataset_id=ds.id,
            name="m_gate",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="m.joblib",
            library_versions_json={},
        )
        r_running = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="running")
        r_await = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="awaiting_approval")
        run_running_id = r_running.id
        run_await_id = r_await.id

    with TestClient(app) as client:
        # Simulate an active running job in the current process -> 409 on chat
        with get_session(engine=eng) as session:
            row = Repository(session).get_run(run_running_id)
            assert row is not None
            row.status = "running"

        res_409 = client.post(f"/api/runs/{run_running_id}/chat", json={"question": "Status?"})
        assert res_409.status_code == 409

        # Approval works when awaiting_approval (and never deploys)
        res_ok = client.post(
            f"/api/runs/{run_await_id}/approve",
            json={"reviewer": "shiba", "notes": "Verified on holdout"},
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["decision"] == "approved"
        assert res_ok.json()["run_status"] == "completed"

        # Second approval attempt on completed run returns 409
        res_dup = client.post(
            f"/api/runs/{run_await_id}/reject",
            json={"reviewer": "shiba", "notes": "Late reject"},
        )
        assert res_dup.status_code == 409

        # Chat rate limiter returns 429 after 10 requests/min on same run
        for _ in range(10):
            assert client.post(f"/api/runs/{run_await_id}/chat", json={"question": "Hi"}).status_code == 200
        assert client.post(f"/api/runs/{run_await_id}/chat", json={"question": "Hi"}).status_code == 429

    eng.dispose()


@pytest.mark.mysql
def test_mysql_api_end_to_end_scenario(mysql_clean_engine: Engine, tmp_path: Path) -> None:
    """Run one built-in demo scenario end-to-end through FastAPI against real MySQL 8."""
    app_settings = AppSettings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data_mysql",
        memory_limit_mb=512,
        mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow_mysql.db').as_posix()}",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic_test",
        llm_provider="fake",
        llm_enabled=False,
        chooser_policy="fixed_playbook",
        chooser_max_attempts=1,
        verifier_bootstrap_resamples=30,
    )
    app = create_app(engine=mysql_clean_engine, app_settings=app_settings)
    with TestClient(app) as client:
        res = client.post(
            "/api/runs",
            json={"scenario_id": "demo_clean_control", "topology": "plain_loop", "seed": 42},
        )
        assert res.status_code == 202
        run_id = res.json()["run_id"]
        detail = _wait_for_run_finish(client, run_id)
        assert detail["status"] in {"completed", "no_safe_repair", "awaiting_approval"}
        chat_res = client.post(f"/api/runs/{run_id}/chat", json={"question": "Summarize"})
        assert chat_res.status_code == 200
        assert chat_res.json()["numbers_verified"] is True

        # Ensure EventBus emitted real steps into MySQL
        poll = client.get(f"/api/runs/{run_id}/events/poll", params={"after_seq": 0})
        assert poll.status_code == 200
        assert len(poll.json()["events"]) >= 2
        assert RunEventType.RUN_FINISHED.value in [e["event_type"] for e in poll.json()["events"]]


def test_startup_marks_interrupted_runs_failed_with_event(tmp_path: Path) -> None:
    """API startup marks leftover running/queued runs from a prior process as failed with an event."""
    db_url = f"sqlite:///{(tmp_path / 'startup_recover.db').as_posix()}"
    command.upgrade(build_alembic_config(db_url), "head")
    eng = get_engine(db_url=db_url)

    with get_session(engine=eng) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="ds_rec",
            source="sklearn",
            parquet_path="ds.parquet",
            row_count=100,
            col_count=3,
            settings_json={},
        )
        mdl = repo.create_model(
            dataset_id=ds.id,
            name="m_rec",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="m.joblib",
            library_versions_json={},
        )
        r_run = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="running")
        repo.append_step(
            run_id=r_run.id,
            seq_no=1,
            agent_name="Inspector",
            event_type=RunEventType.RUN_STARTED.value,
            status_text="Started before crash.",
            payload_json={},
        )
        r_q = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="queued")
        run_id_running = r_run.id
        run_id_queued = r_q.id

    app = create_app(engine=eng)
    with TestClient(app) as client:
        for rid, expected_len in ((run_id_running, 2), (run_id_queued, 1)):
            detail = client.get(f"/api/runs/{rid}")
            assert detail.status_code == 200
            assert detail.json()["status"] == "failed"
            poll = client.get(f"/api/runs/{rid}/events/poll", params={"after_seq": 0})
            events = poll.json()["events"]
            assert len(events) == expected_len
            assert events[-1]["event_type"] == RunEventType.RUN_FAILED.value
            assert "interrupted" in events[-1]["status_text"].lower()
    eng.dispose()


def test_real_lifespan_initializes_engine_recovers_runs_and_shuts_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise create_app(engine=None) through the real lifespan (EventBus.engine, recovery, shutdown)."""
    import modelmedic.api.main as main_mod

    db_url = f"sqlite:///{(tmp_path / 'real_lifespan.db').as_posix()}"
    command.upgrade(build_alembic_config(db_url), "head")
    eng = get_engine(db_url=db_url)

    with get_session(engine=eng) as session:
        repo = Repository(session)
        ds = repo.create_dataset(
            name="ds_life",
            source="sklearn",
            parquet_path="ds.parquet",
            row_count=100,
            col_count=3,
            settings_json={},
        )
        mdl = repo.create_model(
            dataset_id=ds.id,
            name="m_life",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path="m.joblib",
            library_versions_json={},
        )
        r_run = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="running")
        r_q = repo.create_run(dataset_id=ds.id, model_id=mdl.id, status="queued")
        run_id_running, run_id_queued = r_run.id, r_q.id

    monkeypatch.setattr(main_mod, "get_engine", lambda: eng)
    app = create_app(engine=None)
    assert app.state.event_bus.engine is None

    with TestClient(app) as client:
        assert app.state.engine is eng
        assert app.state.event_bus.engine is eng
        assert client.get("/health").json()["db_reachable"] is True
        sc = client.get("/api/scenarios")
        assert sc.status_code == 200
        assert sc.json()["total"] >= 4

        for rid in (run_id_running, run_id_queued):
            detail = client.get(f"/api/runs/{rid}")
            assert detail.status_code == 200
            assert detail.json()["status"] == "failed"
            evs = client.get(f"/api/runs/{rid}/events/poll", params={"after_seq": 0}).json()["events"]
            assert len(evs) == 1
            assert evs[0]["event_type"] == RunEventType.RUN_FAILED.value

        # Also start a quick run so shutdown of run_executor runs with a real pool
        st = client.post(
            "/api/runs",
            json={"scenario_id": "demo_clean_control", "topology": "plain_loop", "seed": 42},
        )
        assert st.status_code == 202
    # Lifespan exit shuts down executor cleanly
    assert app.state.run_executor._shutdown is True
    eng.dispose()


def test_in_process_smoke_demo_noisy_labels_sequential_6(tmp_path: Path) -> None:
    """In-process smoke test: POST demo_noisy_labels (sequential_6), poll /events/poll to completion."""
    app, eng = _test_app_and_engine(tmp_path)
    with TestClient(app) as client:
        start = client.post(
            "/api/runs",
            json={"scenario_id": "demo_noisy_labels", "topology": "sequential_6", "seed": 42},
        )
        assert start.status_code == 202
        run_id = start.json()["run_id"]

        seen_events: list[dict] = []
        after_seq = 0
        deadline = time.monotonic() + 45.0
        terminal_status = ""
        closed = False
        while time.monotonic() < deadline:
            poll = client.get(f"/api/runs/{run_id}/events/poll", params={"after_seq": after_seq})
            assert poll.status_code == 200
            body = poll.json()
            batch = body["events"]
            if batch:
                seen_events.extend(batch)
                after_seq = batch[-1]["seq_no"]
            terminal_status = body["run_status"]
            closed = body["closed"]
            if closed and terminal_status not in {"queued", "running"}:
                break
            time.sleep(0.05)

        assert closed is True
        assert terminal_status in {"completed", "awaiting_approval", "no_safe_repair"}
        assert len(seen_events) >= 3
        seqs = [int(ev["seq_no"]) for ev in seen_events]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    eng.dispose()


def test_scenarios_include_large_variants_and_accepted_demo_top_features_list(tmp_path: Path) -> None:
    """Verify GET /api/scenarios lists large variants and demo_noisy_labels_large is accepted with list top_features."""
    app, eng = _test_app_and_engine(tmp_path)
    app.state.app_settings = app.state.app_settings.model_copy(update={"chooser_max_attempts": 3})
    with TestClient(app) as client:
        sc_res = client.get("/api/scenarios")
        assert sc_res.status_code == 200
        ids = {item["scenario_id"] for item in sc_res.json()["items"]}
        assert {
            "demo_noisy_labels",
            "demo_subgroup_drop",
            "demo_data_shift",
            "demo_clean_control",
            "demo_noisy_labels_large",
            "demo_subgroup_drop_large",
            "demo_data_shift_large",
        } <= ids

        start = client.post(
            "/api/runs",
            json={"scenario_id": "demo_noisy_labels_large", "topology": "sequential_6", "seed": 42},
        )
        assert start.status_code == 202
        rid = start.json()["run_id"]
        detail = _wait_for_run_finish(client, rid, timeout_sec=60.0)
        assert detail["status"] == "awaiting_approval"
        assert detail["verification_result"]["accepted"] is True

        evs = client.get(f"/api/runs/{rid}/events/poll", params={"after_seq": 0}).json()["events"]
        diag_events = [e for e in evs if e["event_type"] == "diagnostic_result" and "top_features" in e["payload"]]
        assert diag_events
        assert isinstance(diag_events[0]["payload"]["top_features"], list)
    eng.dispose()
