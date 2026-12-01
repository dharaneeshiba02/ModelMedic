"""Runs, SSE event stream (with Last-Event-ID replay), and approval/export stubs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from modelmedic.api.event_bus import EventBus, format_sse

router = APIRouter(prefix="/api/runs", tags=["runs"])


def _not_implemented() -> HTTPException:
    return HTTPException(status_code=501, detail="not implemented in M1")


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: int,
    request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    """Stream real backend RunEvents via SSE, replaying missed events from Last-Event-ID."""
    bus: EventBus = request.app.state.event_bus
    after_seq = 0
    if last_event_id is not None and last_event_id.strip():
        try:
            after_seq = max(0, int(last_event_id.strip()))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Last-Event-ID header.") from exc

    async def _event_generator() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue = bus.subscribe(run_id, loop)
        try:
            last_sent = after_seq
            for ev in bus.history(run_id, after_seq=after_seq):
                yield format_sse(ev)
                last_sent = max(last_sent, ev.seq_no)

            if bus.is_closed(run_id):
                return

            while True:
                if await request.is_disconnected():
                    break
                ev = await queue.get()
                if ev is None:
                    break
                if ev.seq_no <= last_sent:
                    continue
                yield format_sse(ev)
                last_sent = ev.seq_no
        finally:
            bus.unsubscribe(run_id, queue)

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


@router.post("")
def start_run_stub() -> None:
    raise _not_implemented()


@router.get("")
def list_runs_stub() -> None:
    raise _not_implemented()


@router.get("/{run_id}/summary")
def run_summary_stub(run_id: int) -> None:
    raise _not_implemented()


@router.post("/{run_id}/approve")
def approve_run_stub(run_id: int) -> None:
    raise _not_implemented()


@router.get("/{run_id}/export")
def export_run_stub(run_id: int) -> None:
    raise _not_implemented()
