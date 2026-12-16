"""Real backend RunEvent emitter backed by EventBus and Repository steps."""

from __future__ import annotations

import threading
from typing import Any

from modelmedic.api.event_bus import EventBus
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.repository import Repository
from modelmedic.pipeline.run_loop import redact_sensitive_text
from modelmedic.types import RunEventType


def _sanitize_payload_value(value: Any, app_settings: AppSettings) -> Any:
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_sanitize_payload_value(item, app_settings) for item in value]
    if isinstance(value, dict):
        return {
            str(k): _sanitize_payload_value(v, app_settings)
            for k, v in value.items()
        }
    return redact_sensitive_text(str(value), app_settings=app_settings)


class AgentEventEmitter:
    """Thread-safe monotonic event emitter for agent nodes (no secrets, no raw rows)."""

    def __init__(
        self,
        *,
        int_run_id: int | None,
        app_settings: AppSettings,
        event_bus: EventBus | None = None,
        repo: Repository | None = None,
    ) -> None:
        self._int_run_id = int_run_id
        self._app_settings = app_settings
        self._event_bus = event_bus
        self._repo = repo
        self._lock = threading.Lock()
        self._seq_no = 0
        self._bus_persists_steps = event_bus is not None and event_bus.engine is not None

    def emit(
        self,
        agent: str,
        event_type: RunEventType,
        status: str,
        message: str,
        *,
        payload: dict[str, Any] | None = None,
        progress: dict[str, int] | None = None,
        duration_ms: int | None = None,
    ) -> int:
        """Emit one monotonic RunEvent to EventBus and persist to `steps` if DB-backed."""
        clean_msg = redact_sensitive_text(message, app_settings=self._app_settings)
        clean_payload: dict[str, Any] = {"agent_status": status}
        if payload:
            for k, v in payload.items():
                clean_payload[k] = _sanitize_payload_value(v, self._app_settings)

        with self._lock:
            self._seq_no += 1
            seq = self._seq_no
            if self._event_bus is not None and self._int_run_id is not None:
                self._event_bus.emit(
                    self._int_run_id,
                    agent,
                    event_type,
                    clean_msg,
                    progress=progress,
                    payload=clean_payload,
                )
            if (
                self._repo is not None
                and self._int_run_id is not None
                and not self._bus_persists_steps
            ):
                self._repo.append_step(
                    run_id=self._int_run_id,
                    seq_no=seq,
                    agent_name=agent,
                    event_type=event_type.value,
                    status_text=clean_msg,
                    payload_json=clean_payload,
                    duration_ms=duration_ms,
                )
        return seq
