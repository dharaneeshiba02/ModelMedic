"""Grounded chat routes backed by ChatMessage persistence, explain_run, and rate limiting."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Query, Request

from modelmedic.agents import chat_assistant_answer
from modelmedic.api.deps import (
    PerRunChatLimiter,
    extract_pipeline_result,
    get_app_settings,
    get_db_engine,
    get_run_or_404,
)
from modelmedic.api.schemas import (
    ChatHistoryResponse,
    ChatMessageItem,
    ChatPostResponse,
    ChatRequest,
)
from modelmedic.db.engine import get_session
from modelmedic.db.repository import Repository
from modelmedic.llm import build_evidence_block, explain_run

router = APIRouter(prefix="/api/runs", tags=["chat"])


def _get_chat_limiter(request: Request) -> PerRunChatLimiter:
    lim: PerRunChatLimiter | None = getattr(request.app.state, "chat_limiter", None)
    if lim is None:
        lim = PerRunChatLimiter()
        request.app.state.chat_limiter = lim
    return lim


@router.post("/{run_id}/chat", response_model=ChatPostResponse)
def post_chat(run_id: int, body: ChatRequest, request: Request) -> ChatPostResponse:
    """Answer a user question grounded strictly in finished-run evidence."""
    engine = get_db_engine(request)
    app_settings = get_app_settings(request)
    with get_session(engine=engine) as session:
        repo = Repository(session)
        run_row = get_run_or_404(repo.get_run, run_id)
        if run_row.status in {"queued", "running"}:
            raise HTTPException(
                status_code=409,
                detail=f"Run {run_id} is still {run_row.status}; wait until it finishes before chatting.",
            )
        if not _get_chat_limiter(request).check_and_record(run_id, time.monotonic()):
            raise HTTPException(status_code=429, detail=f"Chat rate limit exceeded for run {run_id}.")

        res = extract_pipeline_result(run_row)
        fake_resp: str | None = getattr(request.app.state, "fake_chat_response", None)
        if res is not None:
            explained = chat_assistant_answer(
                res,
                body.question,
                app_settings=app_settings,
                fake_response=fake_resp,
            )
        else:
            ev = build_evidence_block(
                run_id=str(run_id),
                status=run_row.status,
                submitted_repair=run_row.accepted_repair,
            )
            explained = explain_run(ev, body.question, settings=app_settings, fake_response=fake_resp)

        repo.save_chat_message(
            run_id=run_id,
            role="user",
            provider=None,
            content=body.question,
            numbers_verified=True,
        )
        repo.save_chat_message(
            run_id=run_id,
            role="assistant",
            provider=explained.provider,
            content=explained.text,
            numbers_verified=explained.number_check.ok,
        )
        return ChatPostResponse(
            run_id=run_id,
            answer=explained.text,
            provider=explained.provider,
            fallback_used=explained.fallback_used,
            numbers_verified=explained.number_check.ok,
            unsupported_numbers=list(explained.number_check.unsupported_numbers),
        )


@router.get("/{run_id}/chat", response_model=ChatHistoryResponse)
def get_chat_history(
    run_id: int,
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ChatHistoryResponse:
    """Return persisted grounded chat history for a run."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        repo = Repository(session)
        get_run_or_404(repo.get_run, run_id)
        rows, total = repo.list_chat_messages(run_id, limit=limit, offset=offset)
        items = [
            ChatMessageItem(
                id=m.id,
                run_id=m.run_id,
                role=m.role,
                provider=m.provider,
                content=m.content,
                numbers_verified=m.numbers_verified,
                created_at=m.created_at,
            )
            for m in rows
        ]
        return ChatHistoryResponse(items=items, total=total, limit=limit, offset=offset)
