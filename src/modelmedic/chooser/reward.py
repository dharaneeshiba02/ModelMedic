"""Validation-only reward computation matching Verifier harm semantics.

Why isolation rules apply here:
    Rewards are computed exclusively from VALIDATION metrics returned by repairs
    or cached VALIDATION evaluation tables, never from held-out verification splits.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from modelmedic.chooser.interface import STOP_ACTION_ID, ActionSpec
from modelmedic.data.settings_loader import AppSettings
from modelmedic.types import Finding, RepairResult, RepairStatus


def _is_stop_action(action: str | ActionSpec) -> bool:
    if isinstance(action, ActionSpec):
        return action.is_stop or action.action_id == STOP_ACTION_ID
    return action == STOP_ACTION_ID


def compute_validation_harm_elsewhere(
    *,
    overall_val_metrics: dict[str, float],
    per_group_val_metrics: dict[str, dict[str, float]],
    baseline_overall_metrics: dict[str, float] | None = None,
    baseline_per_group_metrics: dict[str, dict[str, float]] | None = None,
    target_group: str | None = None,
    min_group_size: int = 30,
    metric_key: str = "accuracy",
) -> float:
    """Compute VALIDATION `harm_elsewhere` matching the Verifier's point rule.

    Equals `max(0.0, overall_drop, worst_other_group_drop)`, restricting other groups
    to those with `val_size >= min_group_size` and excluding `target_group`.
    """
    delta_key = f"delta_{metric_key}"
    if delta_key in overall_val_metrics:
        overall_drop = -float(overall_val_metrics[delta_key])
    elif baseline_overall_metrics is not None and metric_key in baseline_overall_metrics and metric_key in overall_val_metrics:
        overall_drop = float(baseline_overall_metrics[metric_key]) - float(overall_val_metrics[metric_key])
    elif f"baseline_{metric_key}" in overall_val_metrics and metric_key in overall_val_metrics:
        overall_drop = float(overall_val_metrics[f"baseline_{metric_key}"]) - float(overall_val_metrics[metric_key])
    else:
        overall_drop = 0.0

    harm = max(0.0, overall_drop)

    for group_key, g_metrics in per_group_val_metrics.items():
        if target_group is not None and group_key == target_group:
            continue
        g_size = g_metrics.get("val_size")
        if g_size is not None and float(g_size) < float(min_group_size):
            continue

        g_drop = 0.0
        if delta_key in g_metrics:
            g_drop = -float(g_metrics[delta_key])
        elif baseline_per_group_metrics is not None and group_key in baseline_per_group_metrics:
            base_g = baseline_per_group_metrics[group_key]
            if metric_key in base_g and metric_key in g_metrics:
                g_drop = float(base_g[metric_key]) - float(g_metrics[metric_key])
        elif f"baseline_{metric_key}" in g_metrics and metric_key in g_metrics:
            g_drop = float(g_metrics[f"baseline_{metric_key}"]) - float(g_metrics[metric_key])

        harm = max(harm, g_drop)

    return round(float(harm), 6)


def compute_reward(
    *,
    action: str | ActionSpec,
    repair_result: RepairResult | None = None,
    baseline_overall_metrics: dict[str, float] | None = None,
    baseline_per_group_metrics: dict[str, dict[str, float]] | None = None,
    finding: Finding | None = None,
    target_group: str | None = None,
    app_settings: AppSettings | None = None,
    targeted_gain: float | None = None,
    harm_elsewhere: float | None = None,
    time_cost_sec: float | None = None,
    metric_key: str = "accuracy",
) -> float:
    """Compute bounded scalar VALIDATION reward for a candidate repair attempt.

    Formula:
        reward = targeted_gain - harm_weight * harm_elsewhere
                 - time_weight * (time_cost_sec / chooser_time_ref_sec)
        clipped to [-chooser_reward_clip, +chooser_reward_clip].

    `STOP` always receives exact reward `0.0`.
    """
    if _is_stop_action(action):
        return 0.0

    harm_weight = float(app_settings.chooser_harm_weight) if app_settings is not None else 1.0
    time_weight = float(app_settings.chooser_time_weight) if app_settings is not None else 0.05
    time_ref = float(app_settings.chooser_time_ref_sec) if app_settings is not None else 30.0
    reward_clip = float(app_settings.chooser_reward_clip) if app_settings is not None else 1.0
    min_group_size = app_settings.detector_min_group_size if app_settings is not None else 30

    resolved_target_group = target_group
    if resolved_target_group is None and finding is not None:
        resolved_target_group = finding.affected_group or finding.suspect_concentration_group

    resolved_time = float(time_cost_sec) if time_cost_sec is not None else (
        float(repair_result.time_cost_sec) if repair_result is not None else 0.0
    )
    resolved_time = max(0.0, resolved_time)

    if repair_result is not None and repair_result.status != RepairStatus.OK:
        resolved_gain = 0.0 if targeted_gain is None else float(targeted_gain)
        resolved_harm = 0.0 if harm_elsewhere is None else max(0.0, float(harm_elsewhere))
    else:
        if targeted_gain is not None:
            resolved_gain = float(targeted_gain)
        elif repair_result is not None:
            delta_key = f"delta_{metric_key}"
            if delta_key in repair_result.target_val_metrics:
                resolved_gain = float(repair_result.target_val_metrics[delta_key])
            elif (
                metric_key in repair_result.target_val_metrics
                and f"baseline_{metric_key}" in repair_result.target_val_metrics
            ):
                resolved_gain = float(repair_result.target_val_metrics[metric_key]) - float(
                    repair_result.target_val_metrics[f"baseline_{metric_key}"]
                )
            else:
                resolved_gain = 0.0
        else:
            resolved_gain = 0.0

        if harm_elsewhere is not None:
            resolved_harm = max(0.0, float(harm_elsewhere))
        elif repair_result is not None:
            resolved_harm = compute_validation_harm_elsewhere(
                overall_val_metrics=repair_result.overall_val_metrics,
                per_group_val_metrics=repair_result.per_group_val_metrics,
                baseline_overall_metrics=baseline_overall_metrics,
                baseline_per_group_metrics=baseline_per_group_metrics,
                target_group=resolved_target_group,
                min_group_size=min_group_size,
                metric_key=metric_key,
            )
        else:
            resolved_harm = 0.0

    raw = resolved_gain - harm_weight * resolved_harm - time_weight * (resolved_time / time_ref)
    if not math.isfinite(raw):
        return 0.0
    clipped = max(-reward_clip, min(reward_clip, raw))
    return round(float(clipped), 6)


def select_best_candidate(
    improving: Sequence[tuple[ActionSpec, RepairResult, float]],
    *,
    findings: Sequence[Finding],
    app_settings: AppSettings | None = None,
) -> tuple[ActionSpec, RepairResult, float]:
    """Select the winning improving candidate by deterministic validation quality (time_cost=0).

    Tie-breaks stably by ascending `action_id` so wall-clock jitter never changes submission.
    """
    if not improving:
        raise ValueError("select_best_candidate requires at least one improving candidate.")

    def _key(item: tuple[ActionSpec, RepairResult, float]) -> tuple[float, str]:
        spec, repair_res, _ = item
        matching_f = next((f for f in findings if f.failure_type in spec.targets), None)
        det_score = compute_reward(
            action=spec,
            repair_result=repair_res,
            finding=matching_f,
            app_settings=app_settings,
            time_cost_sec=0.0,
        )
        return (-det_score, spec.action_id)

    return min(improving, key=_key)
