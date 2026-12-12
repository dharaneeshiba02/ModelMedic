"""Best-effort JSON artifact writer for slow D1 and D2 calibration tests."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CALIBRATION_RUNS_DIR = Path("data/calibration_runs")


def _git_short_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def write_calibration_artifact(
    study_name: str,
    *,
    categories: dict[str, Any],
    trials: list[dict[str, Any]],
    settings: dict[str, Any],
    out_dir: Path = DEFAULT_CALIBRATION_RUNS_DIR,
) -> Path | None:
    """Write calibration study evidence atomically; never raises so test emission stays safe."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "study": study_name,
            "git_commit": _git_short_commit(),
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "settings": settings,
            "categories": categories,
            "trials": trials,
        }
        dest = out_dir / f"{study_name}.json"
        tmp = out_dir / f".{study_name}.tmp.json"
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(dest)
        return dest
    except Exception:
        return None
