"""Grounded chat route stubs."""

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/runs", tags=["chat"])


def _not_implemented() -> HTTPException:
    return HTTPException(status_code=501, detail="not implemented in M1")


@router.post("/{run_id}/chat")
def post_chat_stub(run_id: int) -> None:
    raise _not_implemented()


@router.get("/{run_id}/chat")
def get_chat_stub(run_id: int) -> None:
    raise _not_implemented()
