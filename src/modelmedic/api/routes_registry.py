"""Model/adapter registry and LLM settings route stubs (no pickle loading in M1 API)."""

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api", tags=["registry"])


def _not_implemented() -> HTTPException:
    return HTTPException(status_code=501, detail="not implemented in M1")


@router.get("/registry/models")
def list_models_stub() -> None:
    raise _not_implemented()


@router.post("/registry/models")
def register_model_stub() -> None:
    raise _not_implemented()


@router.get("/settings/llm")
def get_llm_settings_stub() -> None:
    raise _not_implemented()


@router.put("/settings/llm")
def update_llm_settings_stub() -> None:
    raise _not_implemented()
