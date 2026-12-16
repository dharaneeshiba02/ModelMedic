"""In-process real-event bus with optional DB persistence and Last-Event-ID replay."""

from __future__ import annotations

import asyncio
import threading
from collections import defaultdict
from typing import Any

from sqlalchemy import Engine

from modelmedic.db.engine import get_session
from modelmedic.db.repository import Repository
from modelmedic.types import RunEvent, RunEventType


class EventBus:
    """Stores and streams real backend RunEvents; never invents fake progress."""

    def __init__(self, engine: Engine | None = None) -> None:
        self._engine = engine
        self._lock = threading.Lock()
        self._events: dict[int, list[RunEvent]] = defaultdict(list)
        self._closed: set[int] = set()
        self._subscribers: dict[int, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[RunEvent | None]]]] = defaultdict(list)

    @property
    def engine(self) -> Engine | None:
        """Read-only SQLAlchemy engine bound to this EventBus, if DB-backed."""
        return self._engine

    def emit(
        self,
        run_id: int,
        agent: str,
        event_type: RunEventType,
        status_text: str,
        progress: dict[str, int] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> RunEvent:
        """Record a real backend event, persist to `steps` if DB-backed, and notify subscribers."""
        body = payload or {}
        with self._lock:
            if not self._events[run_id] and self._engine is not None:
                with get_session(engine=self._engine) as session:
                    existing_steps = Repository(session).list_steps(run_id)
                    base_seq = max((s.seq_no for s in existing_steps), default=0)
            else:
                base_seq = max((ev.seq_no for ev in self._events[run_id]), default=0)
            seq_no = base_seq + 1
            event = RunEvent(
                run_id=run_id,
                seq_no=seq_no,
                agent=agent,
                event_type=event_type,
                status_text=status_text,
                progress=progress,
                payload=body,
            )
            self._events[run_id].append(event)
            is_terminal = event_type in {RunEventType.RUN_FINISHED, RunEventType.RUN_FAILED}
            if is_terminal:
                self._closed.add(run_id)
            subs = list(self._subscribers[run_id])

        if self._engine is not None:
            with get_session(engine=self._engine) as session:
                repo = Repository(session)
                repo.append_step(
                    run_id=run_id,
                    seq_no=seq_no,
                    agent_name=agent,
                    event_type=event_type.value,
                    status_text=status_text,
                    payload_json=body,
                )

        for loop, queue in subs:
            loop.call_soon_threadsafe(queue.put_nowait, event)
            if is_terminal:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        return event

    def close_stream(self, run_id: int) -> None:
        """Mark a run's live stream closed so connected SSE clients terminate cleanly."""
        with self._lock:
            self._closed.add(run_id)
            subs = list(self._subscribers[run_id])
        for loop, queue in subs:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    def history(self, run_id: int, after_seq: int = 0) -> list[RunEvent]:
        """Return recorded events for `run_id` with `seq_no > after_seq`."""
        with self._lock:
            cached = [ev for ev in self._events[run_id] if ev.seq_no > after_seq]
        if self._engine is None:
            return cached
        with get_session(engine=self._engine) as session:
            steps = Repository(session).list_steps(run_id)
            out: list[RunEvent] = []
            for st in steps:
                if st.seq_no <= after_seq:
                    continue
                try:
                    ev_type = RunEventType(st.event_type)
                except ValueError:
                    continue
                out.append(
                    RunEvent(
                        run_id=run_id,
                        seq_no=st.seq_no,
                        timestamp=st.created_at,
                        agent=st.agent_name,
                        event_type=ev_type,
                        status_text=st.status_text,
                        payload=dict(st.payload_json or {}),
                    )
                )
            return out

    def is_closed(self, run_id: int) -> bool:
        with self._lock:
            if run_id in self._closed:
                return True
        if self._engine is None:
            return False
        terminal = {RunEventType.RUN_FINISHED, RunEventType.RUN_FAILED}
        if any(ev.event_type in terminal for ev in self.history(run_id)):
            return True
        with get_session(engine=self._engine) as session:
            run = Repository(session).get_run(run_id)
            return run is not None and run.status in {
                "completed",
                "no_safe_repair",
                "failed",
                "awaiting_approval",
            }

    def subscribe(self, run_id: int, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[RunEvent | None]:
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        with self._lock:
            self._subscribers[run_id].append((loop, queue))
        return queue

    def unsubscribe(self, run_id: int, queue: asyncio.Queue[RunEvent | None]) -> None:
        with self._lock:
            self._subscribers[run_id] = [
                (lp, q) for (lp, q) in self._subscribers[run_id] if q is not queue
            ]


def format_sse(event: RunEvent) -> str:
    """Format a RunEvent as a standard Server-Sent Events frame."""
    return (
        f"id: {event.seq_no}\n"
        f"event: {event.event_type.value}\n"
        f"data: {event.model_dump_json()}\n\n"
    )
