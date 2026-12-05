"""Deterministic stop rules and human approval persistence (no VAULT access)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from modelmedic.data.settings_loader import AppSettings
from modelmedic.db.models import Approval
from modelmedic.db.repository import Repository
from modelmedic.types import RepairResult, RepairStatus, VerificationResult


class StopReason(StrEnum):
    """Typed reason returned by `check_stop_rules`."""

    CONTINUE = "continue"
    TARGET_REACHED = "target_reached"
    PLATEAU = "plateau"
    ATTEMPT_BUDGET_EXHAUSTED = "attempt_budget_exhausted"
    TIME_CAP_EXCEEDED = "time_cap_exceeded"
    NO_SAFE_REPAIR = "no_safe_repair"
    AWAITING_APPROVAL = "awaiting_approval"


class StopDecision(BaseModel):
    """Structured loop stopping decision with normalized time ratio for the Chooser."""

    model_config = ConfigDict(frozen=True)

    should_stop: bool
    reason: StopReason
    message: str = Field(min_length=1)
    run_status: Literal["running", "awaiting_approval", "no_safe_repair"] = "running"
    normalized_time_used: float = Field(ge=0.0, le=1.0)


def _extract_val_targeted_accuracy(result: RepairResult) -> float | None:
    if result.status != RepairStatus.OK:
        return None
    if "accuracy" in result.target_val_metrics:
        return float(result.target_val_metrics["accuracy"])
    if "accuracy" in result.overall_val_metrics:
        return float(result.overall_val_metrics["accuracy"])
    return None


def _extract_val_targeted_delta(result: RepairResult) -> float:
    if result.status != RepairStatus.OK:
        return float("-inf")
    if "delta_accuracy" in result.target_val_metrics:
        return float(result.target_val_metrics["delta_accuracy"])
    if "delta_accuracy" in result.overall_val_metrics:
        return float(result.overall_val_metrics["delta_accuracy"])
    return 0.0


def check_stop_rules(
    history: Sequence[RepairResult],
    elapsed_sec: float,
    app_settings: AppSettings,
    *,
    verification_result: VerificationResult | None = None,
    candidate_pool_exhausted: bool = False,
    improvement_eps: float = 1e-6,
) -> StopDecision:
    """Evaluate deterministic stopping rules without exposing raw time caps to the Chooser."""
    cap_sec = float(app_settings.stop_time_cap_sec)
    normalized_time = min(1.0, max(0.0, float(elapsed_sec)) / cap_sec) if cap_sec > 0 else 1.0

    # 1. Explicit final verification outcome separates awaiting_approval vs no_safe_repair cleanly.
    if verification_result is not None:
        if verification_result.accepted:
            return StopDecision(
                should_stop=True,
                reason=StopReason.AWAITING_APPROVAL,
                message="Accepted candidate is ready and awaiting human approval; nothing deployed automatically.",
                run_status="awaiting_approval",
                normalized_time_used=round(normalized_time, 6),
            )
        return StopDecision(
            should_stop=True,
            reason=StopReason.NO_SAFE_REPAIR,
            message="No safe repair passed verification; original model is kept.",
            run_status="no_safe_repair",
            normalized_time_used=round(normalized_time, 6),
        )

    # 2. Target validation accuracy goal reached.
    best_val_acc = max(
        (acc for res in history if (acc := _extract_val_targeted_accuracy(res)) is not None),
        default=None,
    )
    if best_val_acc is not None and best_val_acc >= app_settings.stop_target_metric_value:
        return StopDecision(
            should_stop=True,
            reason=StopReason.TARGET_REACHED,
            message=(
                f"Target validation metric reached ({best_val_acc:.4f} >= "
                f"{app_settings.stop_target_metric_value:.4f})."
            ),
            run_status="running",
            normalized_time_used=round(normalized_time, 6),
        )

    # 3. Hidden wall-clock cap (Chooser only receives `normalized_time_used`).
    if elapsed_sec >= cap_sec:
        return StopDecision(
            should_stop=True,
            reason=StopReason.TIME_CAP_EXCEEDED,
            message="Run time budget reached; stopping further repair attempts.",
            run_status="no_safe_repair" if candidate_pool_exhausted else "running",
            normalized_time_used=1.0,
        )

    # 4. Attempt budget exhausted (or explicit pool exhaustion with no accepted candidate).
    if len(history) >= app_settings.repair_max_attempts:
        has_any_gain = any(_extract_val_targeted_delta(r) > improvement_eps for r in history)
        if candidate_pool_exhausted or not has_any_gain:
            return StopDecision(
                should_stop=True,
                reason=StopReason.NO_SAFE_REPAIR,
                message="No safe repair improved validation within attempt budget; original model is kept.",
                run_status="no_safe_repair",
                normalized_time_used=round(normalized_time, 6),
            )
        return StopDecision(
            should_stop=True,
            reason=StopReason.ATTEMPT_BUDGET_EXHAUSTED,
            message=f"Attempt budget exhausted ({len(history)}/{app_settings.repair_max_attempts}).",
            run_status="running",
            normalized_time_used=round(normalized_time, 6),
        )

    if candidate_pool_exhausted:
        return StopDecision(
            should_stop=True,
            reason=StopReason.NO_SAFE_REPAIR,
            message="No remaining repair candidates produced a safe improvement; original model is kept.",
            run_status="no_safe_repair",
            normalized_time_used=round(normalized_time, 6),
        )

    # 5. Plateau over the last N attempts (`stop_patience`, default 3).
    patience = app_settings.stop_patience
    if len(history) >= patience:
        prior = history[:-patience]
        window = history[-patience:]
        best_before = max([0.0, *(_extract_val_targeted_delta(r) for r in prior)])
        best_in_window = max(_extract_val_targeted_delta(r) for r in window)
        if best_in_window <= best_before + improvement_eps:
            return StopDecision(
                should_stop=True,
                reason=StopReason.PLATEAU,
                message=f"No validation improvement over the last {patience} attempts.",
                run_status="running",
                normalized_time_used=round(normalized_time, 6),
            )

    return StopDecision(
        should_stop=False,
        reason=StopReason.CONTINUE,
        message="Continue repair search.",
        run_status="running",
        normalized_time_used=round(normalized_time, 6),
    )


def mark_run_awaiting_approval(
    repo: Repository,
    run_id: int,
    *,
    accepted_repair: str,
    final_metrics: dict[str, float] | None = None,
) -> None:
    """Transition an accepted run to `awaiting_approval` without auto-deploying."""
    run = repo.get_run(run_id)
    if run is None:
        raise ValueError(f"Run id={run_id} not found.")
    run.status = "awaiting_approval"
    run.accepted_repair = accepted_repair
    if final_metrics is not None:
        run.final_metrics_json = dict(final_metrics)
    repo.session.flush()


def record_approval(
    repo: Repository,
    run_id: int,
    decision: str,
    reviewer: str,
    notes: str | None = None,
) -> Approval:
    """Persist human approval decision in DB, completely separate from Verifier acceptance."""
    return repo.record_approval(
        run_id=run_id,
        decision=decision,
        reviewer=reviewer,
        notes=notes,
    )
