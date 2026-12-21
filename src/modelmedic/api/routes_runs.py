"""Runs, scenarios, SSE/poll event streams, summaries, approvals, and export routes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import Engine

from modelmedic.agents import run_agent_workflow
from modelmedic.api.deps import (
    extract_pipeline_result,
    get_app_settings,
    get_db_engine,
    get_run_or_404,
)
from modelmedic.api.event_bus import EventBus, format_sse
from modelmedic.api.scenarios import DEMO_SCENARIOS, list_demo_scenarios, prepare_demo_scenario
from modelmedic.api.schemas import (
    ApprovalRequest,
    ApprovalResponse,
    ApprovalStatus,
    ChangesSummaryResponse,
    ExportRunResponse,
    PollEventsResponse,
    RunDetailResponse,
    RunListItem,
    RunListResponse,
    ScenarioItem,
    ScenarioListResponse,
    StartRunRequest,
    StartRunResponse,
)
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import get_session
from modelmedic.db.repository import Repository
from modelmedic.pipeline.run_loop import redact_sensitive_text
from modelmedic.types import RunEventType

router = APIRouter(prefix="/api", tags=["runs"])


def _get_executor(request: Request) -> ThreadPoolExecutor:
    ex: ThreadPoolExecutor | None = getattr(request.app.state, "run_executor", None)
    if ex is None:
        ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mm-run")
        request.app.state.run_executor = ex
    return ex


def _execute_run_job(
    *,
    engine: Engine,
    event_bus: EventBus,
    app_settings: AppSettings,
    run_id: int,
    scenario_id: str,
    topology: str,
    seed: int,
) -> None:
    """Execute one run in the single-worker background executor."""
    scoped_app = app_settings.model_copy(update={"n_jobs": min(2, app_settings.n_jobs)})
    work_dir = scoped_app.data_dir / "api_scenarios"
    try:
        with get_session(engine=engine) as session:
            repo = Repository(session)
            run_row = repo.get_run(run_id)
            if run_row is not None:
                run_row.status = "running"
                run_row.started_at = datetime.now(UTC)

        adapter, manifest, ds_settings, overrides, _ = prepare_demo_scenario(
            scenario_id,
            work_dir,
            seed=seed,
            ledger_dir=scoped_app.data_dir,
        )
        with get_session(engine=engine) as session:
            repo = Repository(session)
            run_agent_workflow(
                adapter,
                manifest,
                ds_settings,
                run_id=run_id,
                topology=topology,  # type: ignore[arg-type]
                app_settings=scoped_app,
                repo=repo,
                event_bus=event_bus,
                split_parquet_overrides=overrides,
                seed=seed,
            )
    except Exception as exc:
        safe_msg = redact_sensitive_text(
            f"Run {run_id} failed ({type(exc).__name__}).",
            app_settings=scoped_app,
        )
        event_bus.emit(run_id, "System", RunEventType.RUN_FAILED, safe_msg)
        with get_session(engine=engine) as session:
            repo = Repository(session)
            run_row = repo.get_run(run_id)
            if run_row is not None:
                run_row.status = "failed"
                run_row.finished_at = datetime.now(UTC)
                run_row.final_metrics_json = {"error": safe_msg}


def _build_approval_status(run_status: str, approval_row: object | None) -> ApprovalStatus:
    from modelmedic.db.models import Approval

    if isinstance(approval_row, Approval):
        return ApprovalStatus(
            decision=approval_row.decision,  # type: ignore[arg-type]
            decided_at=approval_row.decided_at,
            reviewer=approval_row.reviewer,
            notes=approval_row.notes,
        )
    if run_status == "awaiting_approval":
        return ApprovalStatus(decision="pending")
    return ApprovalStatus(decision="not_applicable")


def _compute_display_status(
    approval: ApprovalStatus, fallback_status: str, original_reason: str = ""
) -> str:
    if approval.decision == "pending":
        return "Accepted, awaiting approval"
    if approval.decision == "approved":
        return "Accepted and approved"
    if approval.decision == "rejected":
        return "Accepted but rejected by reviewer"
    return original_reason or fallback_status


def _build_run_detail(
    run_id: int,
    run_row: object,
    res: object,
    approval_row: object | None = None,
) -> RunDetailResponse:
    from modelmedic.db.models import Run
    from modelmedic.types import PipelineResult

    assert isinstance(run_row, Run)
    approval = _build_approval_status(run_row.status, approval_row)
    if isinstance(res, PipelineResult):
        ver = res.verification_result
        ver_dict = ver.model_dump(mode="json") if ver is not None else None
        original_reason = ver.reason if ver is not None else res.stop_reason
        changes = ChangesSummaryResponse(
            run_id=run_id,
            status=res.status.value,
            display_status=_compute_display_status(approval, res.status.value, original_reason),
            submitted_candidate_id=res.submitted_candidate_id,
            accepted=ver.accepted if ver is not None else False,
            targeted_gain=ver.targeted_gain if ver is not None else None,
            harm_elsewhere=ver.harm_elsewhere if ver is not None else None,
            reason=original_reason,
            group_metrics_before=dict(ver.vault_before) if ver is not None else {},
            group_metrics_after=dict(ver.vault_after) if ver is not None else {},
        )
        return RunDetailResponse(
            run_id=run_id,
            status=run_row.status,
            topology=run_row.topology,
            accepted_repair=run_row.accepted_repair,
            approval=approval,
            findings=[f.model_dump(mode="json") for f in res.findings],
            diagnosis=dict(res.diagnosis_summary),
            attempts=[a.model_dump(mode="json") for a in res.attempts],
            verification_result=ver_dict,
            changes=changes,
            stop_reason=res.stop_reason,
            total_time_sec=res.total_time_sec,
            chooser_used=res.chooser_used,
        )

    changes = ChangesSummaryResponse(
        run_id=run_id,
        status=run_row.status,
        display_status=_compute_display_status(approval, run_row.status),
    )
    return RunDetailResponse(
        run_id=run_id,
        status=run_row.status,
        topology=run_row.topology,
        accepted_repair=run_row.accepted_repair,
        approval=approval,
        changes=changes,
    )


@router.get("/scenarios", response_model=ScenarioListResponse)
def get_scenarios() -> ScenarioListResponse:
    """List built-in demo scenarios (no file upload required)."""
    items = [
        ScenarioItem(
            scenario_id=s.scenario_id,
            title=s.title,
            failure_family=s.failure_family,
            model_family=s.model_family,
            severity=s.severity,
            n_rows=s.n_rows,
            description=s.description,
        )
        for s in list_demo_scenarios()
    ]
    return ScenarioListResponse(items=items, total=len(items))


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED, response_model=StartRunResponse)
def start_run(body: StartRunRequest, request: Request) -> StartRunResponse:
    """Queue a built-in demo scenario run on the single-worker background executor."""
    if body.scenario_id not in DEMO_SCENARIOS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown scenario_id '{body.scenario_id}'. Call GET /api/scenarios.",
        )
    spec = DEMO_SCENARIOS[body.scenario_id]
    engine = get_db_engine(request)
    app_settings = get_app_settings(request)
    event_bus: EventBus = request.app.state.event_bus
    if event_bus.engine is None:
        event_bus = EventBus(engine=engine)
        request.app.state.event_bus = event_bus

    seed = body.seed if body.seed is not None else app_settings.random_seed
    with get_session(engine=engine) as session:
        repo = Repository(session)
        ds_name = f"demo::{spec.scenario_id}"
        ds = repo.get_or_create_dataset(
            name=ds_name,
            source="sklearn",
            parquet_path=f"demo/{spec.scenario_id}.parquet",
            row_count=spec.n_rows,
            col_count=4,
            settings_json={"target_column": "target", "sensitive_columns": ["grp"]},
        )
        mdl = repo.get_or_create_model(
            dataset_id=ds.id,
            name=f"demo::{spec.model_family}",
            model_family="sklearn",
            adapter_level="refittable",
            task_type="classification",
            artifact_path=f"demo/{spec.scenario_id}_{spec.model_family}.joblib",
            library_versions_json={},
        )
        run = repo.create_run(
            dataset_id=ds.id,
            model_id=mdl.id,
            status="queued",
            topology=body.topology,
        )
        run_id = run.id

    executor = _get_executor(request)
    executor.submit(
        _execute_run_job,
        engine=engine,
        event_bus=event_bus,
        app_settings=app_settings,
        run_id=run_id,
        scenario_id=body.scenario_id,
        topology=body.topology,
        seed=seed,
    )
    return StartRunResponse(
        run_id=run_id,
        scenario_id=body.scenario_id,
        topology=body.topology,
        status="queued",
    )


@router.get("/runs", response_model=RunListResponse)
def list_runs(
    request: Request,
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> RunListResponse:
    """List persisted runs with pagination."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        repo = Repository(session)
        rows, total = repo.list_runs(limit=limit, offset=offset)
        approvals = repo.get_approvals_for_runs([r.id for r in rows])
        items = [
            RunListItem(
                run_id=r.id,
                dataset_id=r.dataset_id,
                model_id=r.model_id,
                topology=r.topology,
                status=r.status,
                accepted_repair=r.accepted_repair,
                approval=_build_approval_status(r.status, approvals.get(r.id)),
                created_at=r.created_at,
                finished_at=r.finished_at,
            )
            for r in rows
        ]
    return RunListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/runs/{run_id}", response_model=RunDetailResponse)
def get_run_detail(run_id: int, request: Request) -> RunDetailResponse:
    """Return full run status, findings, diagnosis, attempts, verification, and Changes summary."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        repo = Repository(session)
        run_row = get_run_or_404(repo.get_run, run_id)
        approval_row = repo.get_approval(run_id)
        res = extract_pipeline_result(run_row)
        return _build_run_detail(run_id, run_row, res, approval_row=approval_row)


@router.get("/runs/{run_id}/summary", response_model=RunDetailResponse)
def get_run_summary(run_id: int, request: Request) -> RunDetailResponse:
    """Alias for `GET /api/runs/{run_id}` (Changes summary & full run result)."""
    return get_run_detail(run_id, request)


@router.get("/runs/{run_id}/events")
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


@router.get("/runs/{run_id}/events/poll", response_model=PollEventsResponse)
def poll_run_events(
    run_id: int,
    request: Request,
    after_seq: int = Query(default=0, ge=0),
) -> PollEventsResponse:
    """JSON polling fallback returning the exact same `RunEvent` sequence as SSE."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        run_row = get_run_or_404(Repository(session).get_run, run_id)
        run_status = run_row.status

    bus: EventBus = request.app.state.event_bus
    events = [ev.model_dump(mode="json") for ev in bus.history(run_id, after_seq=after_seq)]
    closed = bus.is_closed(run_id) or run_status in {
        "awaiting_approval",
        "completed",
        "no_safe_repair",
        "failed",
    }
    return PollEventsResponse(run_id=run_id, events=events, closed=closed, run_status=run_status)


def _record_decision(
    run_id: int, decision: str, body: ApprovalRequest, request: Request
) -> ApprovalResponse:
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        repo = Repository(session)
        run_row = get_run_or_404(repo.get_run, run_id)
        existing = repo.get_approval(run_id)
        if existing is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Run {run_id} already has a recorded decision ('{existing.decision}').",
            )
        if run_row.status != "awaiting_approval":
            raise HTTPException(
                status_code=409,
                detail=f"Run {run_id} has status '{run_row.status}'; only 'awaiting_approval' runs can be {decision}.",
            )
        app_row = repo.record_approval(
            run_id, decision=decision, reviewer=body.reviewer, notes=body.notes
        )
        return ApprovalResponse(
            run_id=run_id,
            decision=decision,  # type: ignore[arg-type]
            reviewer=app_row.reviewer,
            notes=app_row.notes,
            run_status=run_row.status,
            decided_at=app_row.decided_at,
        )


@router.post("/runs/{run_id}/approve", response_model=ApprovalResponse)
def approve_run(run_id: int, body: ApprovalRequest, request: Request) -> ApprovalResponse:
    """Record human approval, set status to `completed`, and append an audit log entry.

    Does NOT promote, overwrite, or deploy any model artifact.
    """
    return _record_decision(run_id, "approved", body, request)


@router.post("/runs/{run_id}/reject", response_model=ApprovalResponse)
def reject_run(run_id: int, body: ApprovalRequest, request: Request) -> ApprovalResponse:
    """Record human rejection, set status to `no_safe_repair`, and append an audit log entry.

    Does NOT promote, overwrite, or deploy any model artifact.
    """
    return _record_decision(run_id, "rejected", body, request)


@router.get("/runs/{run_id}/export", response_model=ExportRunResponse)
def export_run(run_id: int, request: Request) -> ExportRunResponse:
    """Return export metadata summary (never deploys or overwrites models)."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        run_row = get_run_or_404(Repository(session).get_run, run_id)
        return ExportRunResponse(
            run_id=run_id,
            status=run_row.status,
            accepted_repair=run_row.accepted_repair,
            deployed=False,
            note="Manual export only; ModelMedic API never deploys models automatically.",
        )
