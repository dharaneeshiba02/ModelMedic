"""Chooser & benchmark route stubs (chooser compare, benchmark explorer, scaling curves)."""

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api", tags=["chooser"])


def _not_implemented() -> HTTPException:
    return HTTPException(status_code=501, detail="not implemented in M1")


@router.get("/chooser/compare")
def chooser_compare_stub() -> None:
    raise _not_implemented()


@router.get("/benchmark/results")
def benchmark_results_stub() -> None:
    raise _not_implemented()


@router.get("/benchmark/scaling")
def benchmark_scaling_stub() -> None:
    raise _not_implemented()
