"""Chooser comparison, benchmark results, and scaling curve routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request

from modelmedic.api.deps import get_db_engine
from modelmedic.api.schemas import (
    BenchmarkResultsResponse,
    ChooserCompareResponse,
    ScalingResponse,
)
from modelmedic.db.engine import get_session
from modelmedic.db.repository import Repository

router = APIRouter(prefix="/api", tags=["chooser"])

_CAL_PATH = Path("docs/reports/data/calibration_studies.json")
_SCALING_PATH = Path("docs/reports/data/scaling_results.json")


@router.get("/chooser/compare", response_model=ChooserCompareResponse)
def get_chooser_compare() -> ChooserCompareResponse:
    """Return offline chooser comparison metrics from committed calibration summary."""
    if not _CAL_PATH.exists():
        return ChooserCompareResponse(source="unavailable", splits={})
    raw = json.loads(_CAL_PATH.read_text(encoding="utf-8"))
    ec = raw.get("ec_offline_chooser", {})
    return ChooserCompareResponse(
        source=str(ec.get("provenance", {}).get("source_file", _CAL_PATH.as_posix())),
        splits=dict(ec.get("splits", {})),
    )


@router.get("/benchmark/results", response_model=BenchmarkResultsResponse)
def get_benchmark_results(
    request: Request,
    benchmark_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> BenchmarkResultsResponse:
    """Return paginated aggregate benchmark run records from DB."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        rows, total = Repository(session).list_benchmark_run_results_paginated(
            benchmark_id=benchmark_id, limit=limit, offset=offset
        )
        items: list[dict[str, Any]] = [
            {
                "id": r.id,
                "benchmark_id": r.benchmark_id,
                "scenario_id": r.scenario_id,
                "family": r.family,
                "model": r.model,
                "dataset": r.dataset,
                "policy": r.policy,
                "status": r.status,
                "accepted": r.accepted,
                "verifier_gain": r.verifier_gain,
                "verifier_harm": r.verifier_harm,
                "final_gain": r.final_gain,
                "attempts_count": r.attempts_count,
                "time_sec": r.time_sec,
            }
            for r in rows
        ]
        return BenchmarkResultsResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/benchmark/scaling", response_model=ScalingResponse)
def get_benchmark_scaling() -> ScalingResponse:
    """Return recorded scaling curve metrics if available."""
    if not _SCALING_PATH.exists():
        return ScalingResponse(available=False, records=[])
    raw = json.loads(_SCALING_PATH.read_text(encoding="utf-8"))
    records = raw.get("records", []) if isinstance(raw, dict) else []
    return ScalingResponse(available=bool(records), records=list(records))
