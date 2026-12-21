"""Analysis routes: detectors, diagnostics, group comparison, and repair attempts."""

from __future__ import annotations

from fastapi import APIRouter, Request

from modelmedic.api.deps import extract_pipeline_result, get_db_engine, get_run_or_404
from modelmedic.api.scenarios import DEMO_SCENARIOS
from modelmedic.api.schemas import (
    DetectorsResponse,
    DiagnosticsResponse,
    GroupsResponse,
    RepairsResponse,
    RunOverviewResponse,
)
from modelmedic.db.engine import get_session
from modelmedic.db.repository import Repository
from modelmedic.explain.data_story import build_data_story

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


@router.get("/{run_id}/overview", response_model=RunOverviewResponse)
def get_run_overview(run_id: int, request: Request) -> RunOverviewResponse:
    """Return safe aggregate model, split, detector, and group overview (no holdout rows)."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        repo = Repository(session)
        run_row = get_run_or_404(repo.get_run, run_id)
        ds = repo.get_dataset(run_row.dataset_id)
        mdl = repo.get_model(run_row.model_id)
        res = extract_pipeline_result(run_row)

        ds_name = ds.name if ds is not None else ""
        scenario_id = ds_name.removeprefix("demo::") if ds_name.startswith("demo::") else None
        spec = DEMO_SCENARIOS.get(scenario_id) if scenario_id else None
        row_count = ds.row_count if ds is not None else 0
        col_count = ds.col_count if ds is not None else 0
        ds_settings = dict(ds.settings_json) if ds is not None and isinstance(ds.settings_json, dict) else {}
        target_col = ds_settings.get("target_column")
        raw_sens = ds_settings.get("sensitive_columns")
        sensitive_cols = [str(c) for c in raw_sens] if isinstance(raw_sens, list) else []

        # Aggregate split counts only (never read holdout rows or indices)
        train_n = round(row_count * 0.50)
        val_n = round(row_count * 0.15)
        holdout_n = round(row_count * 0.20)
        test_n = max(0, row_count - train_n - val_n - holdout_n)
        split_sizes = {
            "train": train_n,
            "validation": val_n,
            "vault": holdout_n,
            "test": test_n,
        }

        findings = [f.model_dump(mode="json") for f in res.findings] if res is not None else []
        diag = dict(res.diagnosis_summary) if res is not None else {}
        ver = res.verification_result if res is not None else None

        raw_top = diag.get("top_features")
        top_features = [str(x) for x in raw_top] if isinstance(raw_top, list) else []

        noise_est: float | None = None
        suspect_ids: list[int] = []
        for f in findings:
            ev = f.get("evidence_numbers")
            if noise_est is None and isinstance(ev, dict):
                for key in ("estimated_noise_rate", "noise_rate"):
                    val = ev.get(key)
                    if isinstance(val, (int, float)):
                        noise_est = float(val)
                        break
            raw_ids = f.get("suspect_row_ids")
            if isinstance(raw_ids, list):
                for rid in raw_ids:
                    if isinstance(rid, int):
                        suspect_ids.append(rid)

        story = build_data_story(
            run_id=run_id,
            status=run_row.status,
            split_sizes=split_sizes,
            split_sizes_exact=False,
            row_count=row_count,
            findings=findings,
            diagnosis=diag,
            submitted_candidate_id=res.submitted_candidate_id if res is not None else None,
            attempts=[a.model_dump(mode="json") for a in res.attempts] if res is not None else [],
            verification_result=ver,
            stop_reason=res.stop_reason if res is not None else "",
        )
        return RunOverviewResponse(
            run_id=run_id,
            status=run_row.status,
            topology=run_row.topology,
            scenario_id=scenario_id,
            scenario_description=spec.description if spec is not None else None,
            model_name=mdl.name if mdl is not None else "",
            model_family=mdl.model_family if mdl is not None else "",
            adapter_level=mdl.adapter_level if mdl is not None else "",
            task_type=mdl.task_type if mdl is not None else "",
            dataset_name=ds_name,
            dataset_row_count=row_count,
            dataset_col_count=col_count,
            target_column=target_col if isinstance(target_col, str) else None,
            sensitive_columns=sensitive_cols,
            split_sizes=split_sizes,
            split_sizes_exact=False,
            top_features=top_features,
            noise_rate_estimate=noise_est,
            suspect_rows_count=len(suspect_ids),
            suspect_row_ids_preview=suspect_ids[:10],
            group_metrics_before=dict(ver.vault_before) if ver is not None else {},
            group_metrics_after=dict(ver.vault_after) if ver is not None else {},
            detectors=findings,
            diagnosis=diag,
            data_story=[s.model_dump(mode="json") for s in story],
        )
