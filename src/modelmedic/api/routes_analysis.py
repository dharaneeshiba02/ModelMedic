"""Analysis route stubs (detectors, diagnostics, group comparison, repairs)."""

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/runs", tags=["analysis"])


def _not_implemented() -> HTTPException:
    return HTTPException(status_code=501, detail="not implemented in M1")


@router.get("/{run_id}/detectors")
def detectors_stub(run_id: int) -> None:
    raise _not_implemented()


@router.get("/{run_id}/diagnostics")
def diagnostics_stub(run_id: int) -> None:
    raise _not_implemented()


@router.get("/{run_id}/groups")
def groups_stub(run_id: int) -> None:
    raise _not_implemented()


@router.get("/{run_id}/repairs")
def repairs_stub(run_id: int) -> None:
    raise _not_implemented()
