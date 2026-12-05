"""Chooser interface, action space construction, safe LLM payload builder, and hybrid hooks.

Why isolation rules apply here:
    This module operates strictly on TRAIN/VALIDATION context and registry metadata.
    Held-out evaluation splits and verifier internals are never imported or referenced.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from modelmedic.adapters.base import ModelAdapter
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry
from modelmedic.types import (
    AdapterLevel,
    ChooserContext,
    ChooserDecision,
    Diagnosis,
    FailureType,
    Finding,
    RepairAction,
)

STOP_ACTION_ID = "STOP"
LLM_PAYLOAD_SCHEMA_VERSION = "1.0"
MAX_LLM_PAYLOAD_BYTES = 8192

LLM_PAYLOAD_ALLOWLIST_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "diagnosis_summary",
        "findings",
        "model_summary",
        "dataset_summary",
        "budget",
        "tried_actions",
        "candidate_actions",
    }
)

_FORBIDDEN_PAYLOAD_SUBSTRINGS: tuple[str, ...] = (
    "parquet_path",
    "idx_path",
    "raw_rows",
    "row_ids",
    "notes",
)


def _format_level_token(val: Any, *, integer_for_clip: bool = False) -> str:
    """Format a numeric or enum level token cleanly for deterministic ActionSpec IDs."""
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if integer_for_clip and val.is_integer():
            return str(int(val))
        text = f"{val:g}"
        return f"{val:.1f}" if val.is_integer() and "." not in text else text
    return str(val)


class ActionSpec(BaseModel):
    """Discrete arm in the Smart Chooser action space (repair + parameter level, or STOP)."""

    model_config = ConfigDict(frozen=True)

    action_id: str = Field(min_length=1)
    repair_name: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    targets: tuple[FailureType, ...] = ()
    required_level: AdapterLevel | None = None
    is_stop: bool = False
    description: str = ""

    def to_repair_action(self, target_failure: FailureType) -> RepairAction:
        """Convert a non-STOP ActionSpec into a typed RepairAction for `execute_repair`."""
        if self.is_stop or self.repair_name is None or self.required_level is None:
            raise ValueError(f"Action '{self.action_id}' is a STOP/NO_REPAIR action, not a RepairAction.")
        return RepairAction(
            repair_name=self.repair_name,
            parameters=dict(self.parameters),
            target_failure=target_failure,
            required_model_level=self.required_level,
        )


STOP_ACTION = ActionSpec(
    action_id=STOP_ACTION_ID,
    repair_name=None,
    parameters={},
    targets=(),
    required_level=None,
    is_stop=True,
    description="Keep the original model without applying any further repair.",
)


def build_action_catalog(registry: RepairRegistry = DEFAULT_REGISTRY) -> tuple[ActionSpec, ...]:
    """Build the ordered catalog of ActionSpecs from `RepairRegistry` plus explicit STOP."""
    specs: list[ActionSpec] = []
    for repair in registry.list_all():
        level_param: tuple[str, tuple[Any, ...]] | None = None
        for p_name, p_spec in repair.parameters.items():
            if "levels" in p_spec and p_spec["levels"]:
                level_param = (p_name, tuple(p_spec["levels"]))
                break

        if level_param is not None:
            p_name, levels = level_param
            for lvl in levels:
                tok = _format_level_token(lvl, integer_for_clip=(p_name == "clip_max"))
                if p_name == "noise_multiplier":
                    action_id = f"{repair.name}@{tok}x"
                elif p_name == "clip_max":
                    action_id = f"{repair.name}@clip{tok}"
                else:
                    action_id = f"{repair.name}@{tok}"
                specs.append(
                    ActionSpec(
                        action_id=action_id,
                        repair_name=repair.name,
                        parameters={p_name: lvl},
                        targets=repair.targets,
                        required_level=repair.required_level,
                        is_stop=False,
                        description=f"{repair.name} with {p_name}={lvl}",
                    )
                )
        elif repair.name == "group_balance" and "choices" in repair.parameters.get("mode", {}):
            for mode in repair.parameters["mode"]["choices"]:
                specs.append(
                    ActionSpec(
                        action_id=f"{repair.name}_{mode}",
                        repair_name=repair.name,
                        parameters={"mode": mode},
                        targets=repair.targets,
                        required_level=repair.required_level,
                        is_stop=False,
                        description=f"{repair.name} in mode='{mode}'",
                    )
                )
        elif repair.name == "resample_subgroup":
            specs.append(
                ActionSpec(
                    action_id=repair.name,
                    repair_name=repair.name,
                    parameters={},
                    targets=repair.targets,
                    required_level=repair.required_level,
                    is_stop=False,
                    description=f"{repair.name} (default drop + oversample)",
                )
            )
            specs.append(
                ActionSpec(
                    action_id=f"{repair.name}@downweight",
                    repair_name=repair.name,
                    parameters={"action": "downweight"},
                    targets=repair.targets,
                    required_level=repair.required_level,
                    is_stop=False,
                    description=f"{repair.name} (downweight + oversample)",
                )
            )
        else:
            specs.append(
                ActionSpec(
                    action_id=repair.name,
                    repair_name=repair.name,
                    parameters={},
                    targets=repair.targets,
                    required_level=repair.required_level,
                    is_stop=False,
                    description=f"{repair.name} (default parameters)",
                )
            )

    specs.append(STOP_ACTION)
    return tuple(specs)


def _supports_level(required: AdapterLevel | None, level: AdapterLevel) -> bool:
    if required is None or required == AdapterLevel.BLACK_BOX:
        return True
    return level == AdapterLevel.REFITTABLE


def filter_available_actions(
    catalog: Sequence[ActionSpec],
    *,
    adapter: ModelAdapter | None = None,
    adapter_level: AdapterLevel | None = None,
    findings: Sequence[Finding] = (),
    tried_actions: Sequence[str] = (),
    registry: RepairRegistry = DEFAULT_REGISTRY,
    include_stop: bool = True,
) -> tuple[list[ActionSpec], tuple[str, ...]]:
    """Mask actions that the adapter cannot run, were already tried, or mismatch active findings."""
    active_failures = {f.failure_type for f in findings}
    tried_set = set(tried_actions)
    resolved_level = adapter.capability_level if adapter is not None else adapter_level

    supported_by_name: dict[str, bool] = {}
    if adapter is not None and active_failures:
        for failure_type in active_failures:
            for repair in registry.for_failure_and_model(failure_type, adapter):
                supported_by_name[repair.name] = True

    available: list[ActionSpec] = []
    masked: list[str] = []

    for spec in catalog:
        if spec.is_stop:
            if include_stop and spec.action_id not in tried_set:
                available.append(spec)
            elif not include_stop or spec.action_id in tried_set:
                masked.append(spec.action_id)
            continue

        if spec.action_id in tried_set:
            masked.append(spec.action_id)
            continue

        if not active_failures or not (active_failures & set(spec.targets)):
            masked.append(spec.action_id)
            continue

        if adapter is not None:
            can_run = supported_by_name.get(spec.repair_name or "", False)
            if not can_run and spec.repair_name is not None and spec.repair_name in registry:
                can_run = registry.get(spec.repair_name).supports(adapter)
            if not can_run:
                masked.append(spec.action_id)
                continue
        elif resolved_level is not None and not _supports_level(spec.required_level, resolved_level):
            masked.append(spec.action_id)
            continue

        available.append(spec)

    if include_stop and not any(s.is_stop for s in available) and STOP_ACTION_ID not in tried_set:
        available.append(STOP_ACTION)

    return available, tuple(masked)


@runtime_checkable
class Chooser(Protocol):
    """Uniform protocol implemented by SmartChooser, baselines, and LLM comparison slots."""

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        """Choose one action from `available` given aggregate context."""

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Update internal policy state from an observed scalar VALIDATION reward."""


def _validate_llm_payload(payload: dict[str, Any]) -> None:
    """Enforce key allowlist, aggregate-only safety, and byte-size ceiling."""
    extra_keys = set(payload.keys()) - LLM_PAYLOAD_ALLOWLIST_KEYS
    if extra_keys:
        raise ValueError(f"Disallowed top-level LLM payload key(s): {sorted(extra_keys)}")

    serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    if len(serialized.encode("utf-8")) > MAX_LLM_PAYLOAD_BYTES:
        raise ValueError(
            f"LLM payload exceeds size limit ({len(serialized)} > {MAX_LLM_PAYLOAD_BYTES} bytes)."
        )

    lowered = serialized.lower()
    for forbidden in _FORBIDDEN_PAYLOAD_SUBSTRINGS:
        if f'"{forbidden}"' in lowered:
            raise ValueError(f"Forbidden key/reference '{forbidden}' detected in LLM payload.")


def _numeric_evidence_aggregates(evidence: dict[str, float]) -> dict[str, float]:
    """Keep strictly safe bounded scalar summary metrics from detector evidence."""
    safe_keys = (
        "metric_gap",
        "gap",
        "overall_accuracy",
        "group_accuracy",
        "group_size",
        "estimated_noise_rate",
        "noise_rate_threshold",
        "n_suspects_total",
        "n_train_rows",
        "suspect_group_concentration",
        "domain_auc",
        "max_psi",
        "max_missing_rate_gap",
        "n_shifted_features",
    )
    out: dict[str, float] = {}
    for k in safe_keys:
        if k in evidence:
            out[k] = round(float(evidence[k]), 6)
    return out


def context_to_llm_payload(
    context: ChooserContext,
    diagnosis: Diagnosis | None = None,
    *,
    candidate_actions: Sequence[ActionSpec] = (),
    budget_sec: float | None = None,
) -> dict[str, Any]:
    """Build an aggregates-only JSON dictionary for optional LLM routing arms.

    Excludes raw dataset rows, category string values, file paths, and free-text notes.
    """
    findings_summary: list[dict[str, Any]] = []
    if diagnosis is not None:
        for finding in diagnosis.findings[:5]:
            findings_summary.append(
                {
                    "failure_type": finding.failure_type.value,
                    "severity": round(float(finding.severity), 6),
                    "sample_size": int(finding.sample_size),
                    "has_affected_group": finding.affected_group is not None,
                    "metrics": _numeric_evidence_aggregates(finding.evidence_numbers),
                }
            )

    payload: dict[str, Any] = {
        "schema_version": LLM_PAYLOAD_SCHEMA_VERSION,
        "diagnosis_summary": {
            "n_findings": len(diagnosis.findings) if diagnosis is not None else (1 if context.severity > 0 else 0),
            "primary_failure": context.failure_type.value if context.severity > 0 else "clean",
            "severity": round(float(context.severity), 6),
            "affected_group_size": int(context.affected_group_size),
        },
        "findings": findings_summary,
        "model_summary": {
            "model_family": context.model_family,
            "adapter_level": context.adapter_level.value,
        },
        "dataset_summary": {
            "log_rows": round(float(context.log_rows), 6),
            "n_features": int(context.n_features),
            "class_imbalance": round(float(context.class_imbalance), 6),
        },
        "budget": {
            "time_used_sec": round(float(context.time_used_sec), 3),
            "time_budget_sec": round(float(budget_sec), 3) if budget_sec is not None else None,
        },
        "tried_actions": list(context.tried_repairs[:32]),
        "candidate_actions": [
            {
                "action_id": spec.action_id,
                "targets": [t.value for t in spec.targets],
                "required_level": spec.required_level.value if spec.required_level else None,
                "is_stop": spec.is_stop,
            }
            for spec in candidate_actions[:32]
        ],
    }
    _validate_llm_payload(payload)
    return payload


class LLMOnlySlot:
    """Offline-safe comparison slot for an LLM-only chooser (zero network calls by default)."""

    def __init__(
        self,
        *,
        selector_fn: Callable[[dict[str, Any], Sequence[ActionSpec]], str] | None = None,
        diagnosis: Diagnosis | None = None,
        budget_sec: float | None = None,
    ) -> None:
        self._selector_fn = selector_fn
        self._diagnosis = diagnosis
        self._budget_sec = budget_sec

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        if self._selector_fn is None:
            return ChooserDecision(
                selected_repair="unavailable",
                expected_reward=0.0,
                arm_scores={},
                masked_repairs=(),
                used_cold_start=True,
                chooser_version_id=None,
            )

        payload = context_to_llm_payload(
            context,
            self._diagnosis,
            candidate_actions=available,
            budget_sec=self._budget_sec,
        )
        chosen = self._selector_fn(payload, available)
        available_ids = {spec.action_id for spec in available}
        if chosen not in available_ids:
            chosen = STOP_ACTION_ID if STOP_ACTION_ID in available_ids else (
                available[0].action_id if available else "unavailable"
            )
        return ChooserDecision(
            selected_repair=chosen,
            expected_reward=0.0,
            arm_scores={spec.action_id: (1.0 if spec.action_id == chosen else 0.0) for spec in available},
            masked_repairs=(),
            used_cold_start=False,
            chooser_version_id=None,
        )

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """LLM-only slot is stateless with respect to bandit updates."""


def llm_shortlist_then_bandit(
    chooser: Chooser,
    context: ChooserContext,
    available: Sequence[ActionSpec],
    *,
    llm_shortlist_fn: Callable[[dict[str, Any], Sequence[ActionSpec]], Sequence[str]] | None = None,
    diagnosis: Diagnosis | None = None,
    budget_sec: float | None = None,
) -> ChooserDecision:
    """Hybrid Arm A: LLM shortlists safe candidate actions, then bandit/chooser selects."""
    if llm_shortlist_fn is None or not available:
        return chooser.select_action(context, available)

    payload = context_to_llm_payload(
        context,
        diagnosis,
        candidate_actions=available,
        budget_sec=budget_sec,
    )
    shortlist_ids = set(llm_shortlist_fn(payload, available))
    shortlist_ids.add(STOP_ACTION_ID)
    filtered = [spec for spec in available if spec.action_id in shortlist_ids]
    if not filtered:
        filtered = list(available)

    decision = chooser.select_action(context, filtered)
    masked_out = tuple(
        sorted(set(decision.masked_repairs) | {s.action_id for s in available if s not in filtered})
    )
    return decision.model_copy(update={"masked_repairs": masked_out})


def bandit_propose_then_llm_rerank(
    chooser: Chooser,
    context: ChooserContext,
    available: Sequence[ActionSpec],
    *,
    top_k: int = 3,
    llm_rerank_fn: Callable[[dict[str, Any], Sequence[tuple[ActionSpec, float]]], str] | None = None,
    diagnosis: Diagnosis | None = None,
    budget_sec: float | None = None,
) -> ChooserDecision:
    """Hybrid Arm B: Bandit scores candidates and proposes top-k; optional LLM picks winner."""
    base_decision = chooser.select_action(context, available)
    if llm_rerank_fn is None or not available:
        return base_decision

    scored = [
        (spec, float(base_decision.arm_scores.get(spec.action_id, 0.0)))
        for spec in available
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    top_candidates = scored[: max(1, top_k)]
    top_ids = {spec.action_id for spec, _ in top_candidates}

    payload = context_to_llm_payload(
        context,
        diagnosis,
        candidate_actions=[spec for spec, _ in top_candidates],
        budget_sec=budget_sec,
    )
    reranked_id = llm_rerank_fn(payload, top_candidates)
    if reranked_id not in top_ids:
        return base_decision

    return base_decision.model_copy(
        update={
            "selected_repair": reranked_id,
            "expected_reward": float(base_decision.arm_scores.get(reranked_id, base_decision.expected_reward)),
        }
    )
