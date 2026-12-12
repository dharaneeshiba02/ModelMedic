"""Best-effort JSON artifact writer for slow D1 and D2 calibration tests."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CALIBRATION_RUNS_DIR = _REPO_ROOT / "data" / "calibration_runs"
CALIBRATION_ARTIFACT_DIR_ENV = "CALIBRATION_ARTIFACT_DIR"

logger = logging.getLogger(__name__)


def resolve_calibration_runs_dir(out_dir: Path | None = None) -> Path:
    """Resolve calibration artifact directory, anchored to repo root or CALIBRATION_ARTIFACT_DIR."""
    if out_dir is not None:
        return out_dir
    env_override = os.environ.get(CALIBRATION_ARTIFACT_DIR_ENV, "").strip()
    if env_override:
        return Path(env_override)
    return DEFAULT_CALIBRATION_RUNS_DIR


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


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, set):
        return sorted(obj, key=str)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_calibration_artifact(
    study_name: str,
    *,
    categories: dict[str, Any],
    trials: list[dict[str, Any]],
    settings: dict[str, Any],
    out_dir: Path | None = None,
) -> Path | None:
    """Write calibration study evidence atomically; logs warning and returns None on failure."""
    try:
        payload = {
            "study": study_name,
            "git_commit": _git_short_commit(),
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "settings": settings,
            "categories": categories,
            "trials": trials,
        }
        serialized = json.dumps(payload, indent=2, default=_json_default) + "\n"
        target_dir = resolve_calibration_runs_dir(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / f"{study_name}.json"
        tmp = target_dir / f".{study_name}.tmp.json"
        tmp.write_text(serialized, encoding="utf-8")
        tmp.replace(dest)
        return dest
    except Exception as exc:
        logger.warning("Failed to write calibration artifact %s: %s", study_name, exc)
        return None
