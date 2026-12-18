"""Generate committed frontend contract-test JSON fixtures from the real FastAPI app.

Runs the real FastAPI `create_app()` with `TestClient` against a temporary SQLite
database (migrated via Alembic) so every fixture under `frontend/src/test/fixtures/`
comes directly from real Pydantic schemas and backend route responses.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from alembic import command
from modelmedic.api.main import create_app
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import build_alembic_config, get_engine


def _wait_for_run_finish(client: TestClient, run_id: int, timeout_sec: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        res = client.get(f"/api/runs/{run_id}")
        res.raise_for_status()
        payload = res.json()
        if payload["status"] not in {"queued", "running"}:
            return payload
        time.sleep(0.05)
    raise TimeoutError(f"Run {run_id} did not finish within {timeout_sec}s.")


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def export_fixtures(out_dir: Path) -> list[Path]:
    """Call real FastAPI routes via TestClient and write JSON fixtures to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="mm_fx_", ignore_cleanup_errors=True) as tmp_str:
        tmp_path = Path(tmp_str)
        db_url = f"sqlite:///{(tmp_path / 'fixtures.db').as_posix()}"
        command.upgrade(build_alembic_config(db_url), "head")
        eng = get_engine(db_url=db_url)
        app_settings = AppSettings(
            _env_file=None,  # type: ignore[call-arg]
            data_dir=tmp_path / "data",
            memory_limit_mb=512,
            mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            DATABASE_URL="mysql+pymysql://fixture:fixture@localhost:3306/modelmedic",
            llm_provider="fake",
            llm_enabled=False,
            chooser_policy="fixed_playbook",
            chooser_max_attempts=3,
            verifier_bootstrap_resamples=30,
        )
        app = create_app(engine=eng, app_settings=app_settings)

        try:
            with TestClient(app) as client:
                # 1. GET /api/scenarios
                scen_res = client.get("/api/scenarios")
                scen_res.raise_for_status()
                _write_json(out_dir / "scenarios.json", scen_res.json())
                written.append(out_dir / "scenarios.json")

                # 2. POST /api/runs (accepted repair scenario -> awaiting_approval)
                start_res = client.post(
                    "/api/runs",
                    json={
                        "scenario_id": "demo_noisy_labels_large",
                        "topology": "sequential_6",
                        "seed": 42,
                    },
                )
                if start_res.status_code != 202:
                    raise RuntimeError(f"POST /api/runs failed: {start_res.status_code} {start_res.text}")
                _write_json(out_dir / "start_run.json", start_res.json())
                written.append(out_dir / "start_run.json")
                run_id = int(start_res.json()["run_id"])

                # 3. GET /api/runs/{run_id} (awaiting_approval with findings + verification_result)
                awaiting_detail = _wait_for_run_finish(client, run_id)
                if awaiting_detail["status"] != "awaiting_approval":
                    raise RuntimeError(
                        f"Expected demo_noisy_labels_large to reach awaiting_approval, got {awaiting_detail['status']}"
                    )
                _write_json(out_dir / "run_detail_awaiting_approval.json", awaiting_detail)
                written.append(out_dir / "run_detail_awaiting_approval.json")

                # 4. GET /api/runs/{run_id}/events/poll
                poll_res = client.get(f"/api/runs/{run_id}/events/poll", params={"after_seq": 0})
                poll_res.raise_for_status()
                _write_json(out_dir / "events_poll.json", poll_res.json())
                written.append(out_dir / "events_poll.json")

                # 5. POST /api/runs/{run_id}/chat (template fallback when number check rejects ungrounded output)
                app.state.fake_chat_response = "Accuracy jumped 99.9%."
                chat_fb_res = client.post(
                    f"/api/runs/{run_id}/chat",
                    json={"question": "What happened during this run?"},
                )
                chat_fb_res.raise_for_status()
                _write_json(out_dir / "chat_post_fallback.json", chat_fb_res.json())
                written.append(out_dir / "chat_post_fallback.json")

                # 6. GET /api/runs/{run_id}/chat
                chat_hist_res = client.get(f"/api/runs/{run_id}/chat")
                chat_hist_res.raise_for_status()
                _write_json(out_dir / "chat_history.json", chat_hist_res.json())
                written.append(out_dir / "chat_history.json")

                # 7. POST /api/runs/{run_id}/approve -> GET /api/runs/{run_id}
                approve_res = client.post(
                    f"/api/runs/{run_id}/approve",
                    json={"reviewer": "reviewer", "notes": "Verified holdout gain and harm bounds"},
                )
                approve_res.raise_for_status()
                _write_json(out_dir / "approve_run.json", approve_res.json())
                written.append(out_dir / "approve_run.json")

                approved_detail = client.get(f"/api/runs/{run_id}")
                approved_detail.raise_for_status()
                _write_json(out_dir / "run_detail_approved.json", approved_detail.json())
                written.append(out_dir / "run_detail_approved.json")

                # 8. Clean control run (completed without findings/verification_result) + GET /api/runs
                clean_start = client.post(
                    "/api/runs",
                    json={
                        "scenario_id": "demo_clean_control",
                        "topology": "plain_loop",
                        "seed": 42,
                    },
                )
                if clean_start.status_code != 202:
                    raise RuntimeError(f"POST /api/runs clean failed: {clean_start.status_code}")
                clean_id = int(clean_start.json()["run_id"])
                clean_detail = _wait_for_run_finish(client, clean_id)
                _write_json(out_dir / "run_detail_clean.json", clean_detail)
                written.append(out_dir / "run_detail_clean.json")

                runs_res = client.get("/api/runs", params={"limit": 10, "offset": 0})
                runs_res.raise_for_status()
                _write_json(out_dir / "runs_list.json", runs_res.json())
                written.append(out_dir / "runs_list.json")
        finally:
            eng.dispose()

    return written


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export real FastAPI TestClient responses to frontend/src/test/fixtures/."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("frontend/src/test/fixtures"),
        help="Destination directory for JSON fixtures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    written = export_fixtures(args.out_dir)
    for path in written:
        print(f"Wrote {path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
