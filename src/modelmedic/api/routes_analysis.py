"""Analysis routes: detectors, diagnostics, group comparison, and repair attempts."""

from __future__ import annotations

from fastapi import APIRouter, Request

from modelmedic.api.deps import extract_pipeline_result, get_db_engine, get_run_or_404
from modelmedic.api.schemas import (
    DetectorsResponse,
    DiagnosticsResponse,
    GroupsResponse,
    RepairsResponse,
)
from modelmedic.db.engine import get_session
from modelmedic.db.repository import Repository

router = APIRouter(prefix="/api/runs", tags=["analysis"])


@router.get("/{run_id}/detectors", response_model=DetectorsResponse)
def get_run_detectors(run_id: int, request: Request) -> DetectorsResponse:
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        run_row = get_run_or_404(Repository(session).get_run, run_id)
        res = extract_pipeline_result(run_row)
        findings = [f.model_dump(mode="json") for f in res.findings] if res is not None else []
        return DetectorsResponse(run_id=run_id, findings=findings)


@router.get("/{run_id}/diagnostics", response_model=DiagnosticsResponse)
def get_run_diagnostics(run_id: int, request: Request) -> DiagnosticsResponse:
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        run_row = get_run_or_404(Repository(session).get_run, run_id)
        res = extract_pipeline_result(run_row)
        diag = dict(res.diagnosis_summary) if res is not None else {}
        return DiagnosticsResponse(run_id=run_id, diagnosis=diag)


@router.get("/{run_id}/groups", response_model=GroupsResponse)
def get_run_groups(run_id: int, request: Request) -> GroupsResponse:
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        run_row = get_run_or_404(Repository(session).get_run, run_id)
        res = extract_pipeline_result(run_row)
        ver = res.verification_result if res is not None else None
        return GroupsResponse(
            run_id=run_id,
            before=dict(ver.vault_before) if ver is not None else {},
            after=dict(ver.vault_after) if ver is not None else {},
        )


@router.get("/{run_id}/repairs", response_model=RepairsResponse)
def get_run_repairs(run_id: int, request: Request) -> RepairsResponse:
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        run_row = get_run_or_404(Repository(session).get_run, run_id)
        res = extract_pipeline_result(run_row)
        if res is None:
            return RepairsResponse(run_id=run_id, attempts=[])
        ver = res.verification_result
        return RepairsResponse(
            run_id=run_id,
            submitted_candidate_id=res.submitted_candidate_id,
            attempts=[a.model_dump(mode="json") for a in res.attempts],
            verification_result=ver.model_dump(mode="json") if ver is not None else None,
        )
