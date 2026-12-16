"""Typed state schema for LangGraph 6-agent repair workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypedDict

from modelmedic.adapters.base import ModelAdapter
from modelmedic.chooser import ActionSpec, Chooser
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import PublicSplitManifest, SplitManifest, SplitName
from modelmedic.db.repository import Repository
from modelmedic.repairs.registry import RepairRegistry
from modelmedic.types import (
    DatasetSettings,
    Diagnosis,
    Finding,
    PipelineAttempt,
    PipelineResult,
    RepairResult,
    VerificationResult,
)

AgentTopology = Literal["plain_loop", "sequential_6", "parallel_critic"]


class AgentWorkflowState(TypedDict, total=False):
    """Shared state passed across Inspector, Investigator, Strategist, Fixer, Critic, Verifier."""

    run_id: str
    int_run_id: int | None
    topology: AgentTopology
    seed: int
    input_fp: str
    t_start: float

    adapter: ModelAdapter
    manifest: SplitManifest
    pub_manifest: PublicSplitManifest
    settings: DatasetSettings
    app_settings: AppSettings
    chooser: Chooser
    chooser_used: str
    registry: RepairRegistry
    repo: Repository | None
    emitter: Any
    verifier_token: Any | None
    split_parquet_overrides: dict[SplitName, Path] | None
    public_overrides: dict[SplitName, Path]
    dataset_id: int | None
    model_id: int | None
    scenario_id: int | None

    findings: list[Finding]
    diagnosis: Diagnosis | None
    diag_summary: dict[str, Any]

    selected_spec: ActionSpec | None
    strategist_explanation: str
    attempts: list[PipelineAttempt]
    candidates: list[tuple[ActionSpec, RepairResult, float]]

    best_spec: ActionSpec | None
    best_res: RepairResult | None
    verify_finding: Finding | None
    resolved_target_group: str | None

    critic_passed: bool
    critic_reason: str
    secondary_val_passed: bool
    secondary_val_reason: str

    verification_result: VerificationResult | None
    pipeline_result: PipelineResult | None
