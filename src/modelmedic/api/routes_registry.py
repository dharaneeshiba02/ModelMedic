"""Model/adapter registry and redacted LLM settings routes."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request, status

from modelmedic.api.deps import get_app_settings, get_db_engine
from modelmedic.api.schemas import (
    LLMSettingsResponse,
    ModelRegistryItem,
    ModelRegistryListResponse,
    RegisterModelRequest,
    UpdateLLMSettingsRequest,
)
from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.engine import get_session
from modelmedic.db.repository import Repository

router = APIRouter(prefix="/api", tags=["registry"])


def _llm_response(cfg: AppSettings) -> LLMSettingsResponse:
    return LLMSettingsResponse(
        llm_enabled=cfg.llm_enabled,
        llm_provider=cfg.llm_provider,
        llm_base_url=cfg.llm_base_url,
        llm_model=cfg.llm_model,
        has_llm_api_key=cfg.llm_api_key is not None,
        has_google_ai_studio_api_key=cfg.google_ai_studio_api_key is not None,
        has_groq_api_key=cfg.groq_api_key is not None,
        has_nvidia_nim_api_key=cfg.nvidia_nim_api_key is not None,
        has_deepseek_api_key=cfg.deepseek_api_key is not None,
    )


@router.get("/registry/models", response_model=ModelRegistryListResponse)
def list_models(
    request: Request,
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ModelRegistryListResponse:
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        rows, total = Repository(session).list_models(limit=limit, offset=offset)
        items = [
            ModelRegistryItem(
                id=m.id,
                name=m.name,
                model_family=m.model_family,
                adapter_level=m.adapter_level,
                task_type=m.task_type,
                artifact_path=m.artifact_path,
                created_at=m.created_at,
            )
            for m in rows
        ]
        return ModelRegistryListResponse(items=items, total=total, limit=limit, offset=offset)


@router.post("/registry/models", status_code=status.HTTP_201_CREATED, response_model=ModelRegistryItem)
def register_model(body: RegisterModelRequest, request: Request) -> ModelRegistryItem:
    """Register model metadata in DB without loading untrusted pickle files."""
    engine = get_db_engine(request)
    with get_session(engine=engine) as session:
        m = Repository(session).create_model(
            name=body.name,
            model_family=body.model_family,
            adapter_level=body.adapter_level,
            task_type=body.task_type,
            artifact_path=body.artifact_path,
            library_versions_json=body.library_versions_json,
        )
        return ModelRegistryItem(
            id=m.id,
            name=m.name,
            model_family=m.model_family,
            adapter_level=m.adapter_level,
            task_type=m.task_type,
            artifact_path=m.artifact_path,
            created_at=m.created_at,
        )


@router.get("/settings/llm", response_model=LLMSettingsResponse)
def get_llm_settings(request: Request) -> LLMSettingsResponse:
    return _llm_response(get_app_settings(request))


@router.put("/settings/llm", response_model=LLMSettingsResponse)
def update_llm_settings(body: UpdateLLMSettingsRequest, request: Request) -> LLMSettingsResponse:
    """Update non-secret LLM display/provider settings in memory (never accepts or echoes keys)."""
    cfg = get_app_settings(request)
    updates: dict[str, object] = {}
    if body.llm_enabled is not None:
        updates["llm_enabled"] = body.llm_enabled
    if body.llm_provider is not None:
        updates["llm_provider"] = body.llm_provider
    if body.llm_base_url is not None:
        updates["llm_base_url"] = body.llm_base_url.strip()
    if body.llm_model is not None:
        updates["llm_model"] = body.llm_model.strip()
    if updates:
        cfg = cfg.model_copy(update=updates)
        request.app.state.app_settings = cfg
    return _llm_response(cfg)
