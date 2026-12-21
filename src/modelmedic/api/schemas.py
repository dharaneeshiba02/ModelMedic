"""Typed Pydantic schemas for M3 FastAPI endpoints (never exposes secrets or raw rows)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from modelmedic.agents.state import AgentTopology


class ScenarioItem(BaseModel):
    scenario_id: str
    title: str
    failure_family: str
    model_family: str
    severity: float
    n_rows: int
    description: str


class ScenarioListResponse(BaseModel):
    items: list[ScenarioItem]
    total: int


class StartRunRequest(BaseModel):
    scenario_id: str = Field(min_length=1, max_length=128)
    topology: AgentTopology = "sequential_6"
    seed: int | None = Field(default=None, ge=0)


class StartRunResponse(BaseModel):
    run_id: int
    scenario_id: str
    topology: AgentTopology
    status: str


class ApprovalStatus(BaseModel):
    decision: Literal["approved", "rejected", "pending", "not_applicable"]
    decided_at: datetime | None = None
    reviewer: str | None = None
    notes: str | None = None


class RunListItem(BaseModel):
    run_id: int
    dataset_id: int
    model_id: int
    topology: str
    status: str
    accepted_repair: str | None = None
    approval: ApprovalStatus
    created_at: datetime
    finished_at: datetime | None = None


class RunListResponse(BaseModel):
    items: list[RunListItem]
    total: int
    limit: int
    offset: int


class ChangesSummaryResponse(BaseModel):
    run_id: int
    status: str
    display_status: str = ""
    submitted_candidate_id: str | None = None
    accepted: bool = False
    targeted_gain: float | None = None
    harm_elsewhere: float | None = None
    reason: str = ""
    group_metrics_before: dict[str, Any] = Field(default_factory=dict)
    group_metrics_after: dict[str, Any] = Field(default_factory=dict)


class RunDetailResponse(BaseModel):
    run_id: int
    status: str
    topology: str
    accepted_repair: str | None = None
    approval: ApprovalStatus
    findings: list[dict[str, Any]] = Field(default_factory=list)
    diagnosis: dict[str, Any] = Field(default_factory=dict)
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    verification_result: dict[str, Any] | None = None
    changes: ChangesSummaryResponse
    stop_reason: str = ""
    total_time_sec: float = 0.0
    chooser_used: str = ""


class PollEventsResponse(BaseModel):
    run_id: int
    events: list[dict[str, Any]]
    closed: bool
    run_status: str


class ApprovalRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=64)
    notes: str | None = Field(default=None, max_length=500)


class ApprovalResponse(BaseModel):
    run_id: int
    decision: Literal["approved", "rejected"]
    reviewer: str
    notes: str | None = None
    run_status: str
    decided_at: datetime


class ExportRunResponse(BaseModel):
    run_id: int
    status: str
    accepted_repair: str | None = None
    deployed: bool = False
    note: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class ChatPostResponse(BaseModel):
    run_id: int
    answer: str
    provider: str
    fallback_used: bool
    numbers_verified: bool
    unsupported_numbers: list[str] = Field(default_factory=list)


class ChatMessageItem(BaseModel):
    id: int
    run_id: int
    role: str
    provider: str | None = None
    content: str
    numbers_verified: bool
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    items: list[ChatMessageItem]
    total: int
    limit: int
    offset: int


class DetectorsResponse(BaseModel):
    run_id: int
    findings: list[dict[str, Any]]


class DiagnosticsResponse(BaseModel):
    run_id: int
    diagnosis: dict[str, Any]


class GroupsResponse(BaseModel):
    run_id: int
    before: dict[str, Any]
    after: dict[str, Any]


class RepairsResponse(BaseModel):
    run_id: int
    submitted_candidate_id: str | None = None
    attempts: list[dict[str, Any]]
    verification_result: dict[str, Any] | None = None


class RunOverviewResponse(BaseModel):
    run_id: int
    status: str
    topology: str
    scenario_id: str | None = None
    scenario_description: str | None = None
    model_name: str = ""
    model_family: str = ""
    adapter_level: str = ""
    task_type: str = ""
    dataset_name: str = ""
    dataset_row_count: int = 0
    dataset_col_count: int = 0
    target_column: str | None = None
    sensitive_columns: list[str] = Field(default_factory=list)
    split_sizes: dict[str, int] = Field(default_factory=dict)
    split_sizes_exact: bool = False
    top_features: list[str] = Field(default_factory=list)
    noise_rate_estimate: float | None = None
    suspect_rows_count: int = 0
    suspect_row_ids_preview: list[int] = Field(default_factory=list)
    group_metrics_before: dict[str, Any] = Field(default_factory=dict)
    group_metrics_after: dict[str, Any] = Field(default_factory=dict)
    detectors: list[dict[str, Any]] = Field(default_factory=list)
    diagnosis: dict[str, Any] = Field(default_factory=dict)
    data_story: list[dict[str, Any]] = Field(default_factory=list)


class ChooserCompareResponse(BaseModel):
    source: str
    splits: dict[str, Any]


class BenchmarkResultsResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int
    limit: int
    offset: int


class ScalingResponse(BaseModel):
    available: bool
    records: list[dict[str, Any]]


class ModelRegistryItem(BaseModel):
    id: int
    name: str
    model_family: str
    adapter_level: str
    task_type: str
    artifact_path: str
    created_at: datetime


class ModelRegistryListResponse(BaseModel):
    items: list[ModelRegistryItem]
    total: int
    limit: int
    offset: int


class RegisterModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    model_family: Literal["sklearn", "xgboost", "lightgbm", "catboost", "mlp", "onnx"]
    adapter_level: Literal["black_box", "refittable"]
    task_type: Literal["classification", "regression"] = "classification"
    artifact_path: str = Field(min_length=1, max_length=512)
    library_versions_json: dict[str, str] = Field(default_factory=dict)


class LLMSettingsResponse(BaseModel):
    llm_enabled: bool
    llm_provider: str
    llm_base_url: str
    llm_model: str
    has_llm_api_key: bool
    has_google_ai_studio_api_key: bool
    has_groq_api_key: bool
    has_nvidia_nim_api_key: bool
    has_deepseek_api_key: bool


class UpdateLLMSettingsRequest(BaseModel):
    llm_enabled: bool | None = None
    llm_provider: Literal[
        "google_ai_studio",
        "groq",
        "nvidia_nim",
        "deepseek_flash",
        "ollama",
        "openai_compatible",
        "fake",
        "template",
    ] | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
