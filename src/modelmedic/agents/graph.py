"""LangGraph 6-agent workflow topologies (`plain_loop`, `sequential_6`, `parallel_critic`)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast

from modelmedic.adapters.base import ModelAdapter
from modelmedic.agents.events import AgentEventEmitter
from modelmedic.agents.nodes import (
    critic_node,
    fixer_node,
    inspector_node,
    investigator_node,
    secondary_validation_node,
    strategist_node,
    verifier_node,
)
from modelmedic.agents.state import AgentTopology, AgentWorkflowState
from modelmedic.api.event_bus import EventBus
from modelmedic.chooser import Chooser
from modelmedic.data.settings_loader import AppSettings
from modelmedic.data.splits import SplitManifest, SplitName, to_public_manifest
from modelmedic.db.repository import Repository
from modelmedic.pipeline.run_loop import (
    _PIPELINE_RUN_CACHE,
    _compute_input_fingerprint,
    _ensure_db_run,
    _resolve_chooser,
    run_repair_pipeline,
)
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry
from modelmedic.types import DatasetSettings, PipelineResult, RunEventType


def _build_langgraph(topology: AgentTopology) -> Any:
    """Lazily import langgraph and compile `sequential_6` or `parallel_critic` workflow."""
    from langgraph.graph import END, START, StateGraph

    builder: Any = StateGraph(cast(Any, AgentWorkflowState))
    builder.add_node("inspector", inspector_node)
    builder.add_node("investigator", investigator_node)
    builder.add_node("strategist", strategist_node)
    builder.add_node("fixer", fixer_node)
    builder.add_node("critic", critic_node)
    builder.add_node("verifier", verifier_node)

    builder.add_edge(START, "inspector")
    builder.add_edge("inspector", "investigator")
    builder.add_edge("investigator", "strategist")
    builder.add_edge("strategist", "fixer")

    if topology == "parallel_critic":
        builder.add_node("secondary_validation", secondary_validation_node)
        builder.add_edge("fixer", "critic")
        builder.add_edge("fixer", "secondary_validation")
        builder.add_edge("critic", "verifier")
        builder.add_edge("secondary_validation", "verifier")
    else:
        builder.add_edge("fixer", "critic")
        builder.add_edge("critic", "verifier")

    builder.add_edge("verifier", END)
    return builder.compile()


def run_agent_workflow(
    adapter: ModelAdapter,
    manifest: SplitManifest,
    settings: DatasetSettings,
    *,
    run_id: int | str,
    topology: AgentTopology = "sequential_6",
    app_settings: AppSettings | None = None,
    chooser: Chooser | None = None,
    repo: Repository | None = None,
    event_bus: EventBus | None = None,
    verifier_token: Any | None = None,
    split_parquet_overrides: dict[SplitName, Path] | None = None,
    registry: RepairRegistry = DEFAULT_REGISTRY,
    dataset_id: int | None = None,
    model_id: int | None = None,
    scenario_id: int | None = None,
    seed: int | None = None,
) -> PipelineResult:
    """Execute the 6-agent workflow under `plain_loop`, `sequential_6`, or `parallel_critic`."""
    run_key = str(run_id).strip()
    if not run_key:
        raise ValueError("A non-empty run_id is required by run_agent_workflow.")

    if topology == "plain_loop":
        return run_repair_pipeline(
            adapter,
            manifest,
            settings,
            run_id=run_key,
            app_settings=app_settings,
            chooser=chooser,
            repo=repo,
            event_bus=event_bus,
            verifier_token=verifier_token,
            split_parquet_overrides=split_parquet_overrides,
            registry=registry,
            dataset_id=dataset_id,
            model_id=model_id,
            scenario_id=scenario_id,
            seed=seed,
        )

    resolved_app = app_settings or AppSettings(
        data_dir=Path("data"),
        memory_limit_mb=512,
        mlflow_uri="sqlite:///mlflow.db",
        DATABASE_URL="mysql+pymysql://test:test@localhost:3306/modelmedic",
    )
    resolved_seed = seed if seed is not None else resolved_app.random_seed
    active_chooser, chooser_used, _ = _resolve_chooser(
        chooser, resolved_app, repo, resolved_seed
    )
    base_fp = _compute_input_fingerprint(
        manifest, adapter, settings, chooser_used, resolved_app, resolved_seed
    )
    input_fp = f"{topology}:{base_fp}"

    int_run_id: int | None = int(run_key) if run_key.isdigit() else None
    if repo is not None and int_run_id is not None:
        existing_run = repo.get_run(int_run_id)
        if (
            existing_run is not None
            and isinstance(existing_run.final_metrics_json, dict)
            and "_pipeline_result" in existing_run.final_metrics_json
            and existing_run.final_metrics_json.get("_input_fingerprint") == input_fp
        ):
            return PipelineResult.model_validate(existing_run.final_metrics_json["_pipeline_result"])

    if run_key in _PIPELINE_RUN_CACHE:
        cached_fp, cached_res = _PIPELINE_RUN_CACHE[run_key]
        if cached_fp == input_fp:
            return cached_res
        _PIPELINE_RUN_CACHE.pop(run_key, None)

    if repo is not None and int_run_id is not None:
        _ensure_db_run(
            repo,
            int_run_id,
            manifest,
            adapter,
            settings,
            dataset_id=dataset_id,
            model_id=model_id,
            scenario_id=scenario_id,
        )

    emitter = AgentEventEmitter(
        int_run_id=int_run_id,
        app_settings=resolved_app,
        event_bus=event_bus,
        repo=repo,
    )
    emitter.emit(
        "System",
        RunEventType.RUN_STARTED,
        "started",
        f"Starting {topology} agent workflow.",
        payload={"topology": topology},
    )

    pub_overrides = (
        {k: v for k, v in split_parquet_overrides.items() if k in (SplitName.TRAIN, SplitName.VALIDATION)}
        if split_parquet_overrides
        else {}
    )
    graph = _build_langgraph(topology)
    init_state: AgentWorkflowState = {
        "run_id": run_key,
        "int_run_id": int_run_id,
        "topology": topology,
        "seed": resolved_seed,
        "input_fp": input_fp,
        "t_start": time.perf_counter(),
        "adapter": adapter,
        "manifest": manifest,
        "pub_manifest": to_public_manifest(manifest),
        "settings": settings,
        "app_settings": resolved_app,
        "chooser": active_chooser,
        "chooser_used": chooser_used,
        "registry": registry,
        "repo": repo,
        "emitter": emitter,
        "verifier_token": verifier_token,
        "split_parquet_overrides": split_parquet_overrides,
        "public_overrides": pub_overrides,
        "dataset_id": dataset_id,
        "model_id": model_id,
        "scenario_id": scenario_id,
    }
    final_state = graph.invoke(init_state)
    result = final_state.get("pipeline_result")
    assert isinstance(result, PipelineResult)
    return result
