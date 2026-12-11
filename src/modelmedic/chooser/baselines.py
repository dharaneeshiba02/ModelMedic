"""Deterministic baseline chooser strategies implementing the `Chooser` protocol."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from modelmedic.chooser.context import get_context_feature_value
from modelmedic.chooser.interface import STOP_ACTION_ID, ActionSpec
from modelmedic.types import ChooserContext, ChooserDecision, FailureType

# Estimated relative execution cost tier (ascending = cheapest first).
_ACTION_COST_ORDER: dict[str, float] = {
    "threshold_postprocess": 1.0,
    "subgroup_reweight@1.5": 2.0,
    "subgroup_reweight@2.0": 2.1,
    "subgroup_reweight@4.0": 2.2,
    "group_balance_undersample": 2.5,
    "group_balance_oversample": 3.0,
    "importance_reweight@clip5": 4.0,
    "importance_reweight@clip10": 4.1,
    "importance_reweight@clip20": 4.2,
    "downweight_noise@0.1": 5.0,
    "downweight_noise@0.2": 5.1,
    "downweight_noise@0.5": 5.2,
    "drop_suspect_labels@0.5x": 6.0,
    "drop_suspect_labels@1.0x": 6.1,
    "relabel_high_conf@0.85": 7.0,
    "relabel_high_conf@0.9": 7.1,
    "relabel_high_conf@0.95": 7.2,
    "resample_subgroup": 8.0,
    "resample_subgroup@downweight": 8.1,
}


def _cost_key(spec: ActionSpec) -> tuple[float, str]:
    if spec.is_stop:
        return (1e9, spec.action_id)
    if spec.action_id in _ACTION_COST_ORDER:
        return (_ACTION_COST_ORDER[spec.action_id], spec.action_id)
    return (100.0, spec.action_id)


def _stop_decision(available: Sequence[ActionSpec]) -> ChooserDecision:
    ids = [s.action_id for s in available]
    stop_id = STOP_ACTION_ID if STOP_ACTION_ID in ids else (ids[0] if ids else STOP_ACTION_ID)
    return ChooserDecision(
        selected_repair=stop_id,
        expected_reward=0.0,
        arm_scores={aid: (0.0 if aid == STOP_ACTION_ID else -1.0) for aid in ids},
        masked_repairs=(),
        used_cold_start=False,
    )


class RandomBaseline:
    """Seeded uniform random baseline over currently available actions."""

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(self.seed)

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        if not available:
            return _stop_decision(available)
        idx = int(self._rng.integers(0, len(available)))
        chosen = available[idx]
        uniform_prob = round(1.0 / len(available), 6)
        return ChooserDecision(
            selected_repair=chosen.action_id,
            expected_reward=0.0,
            arm_scores={spec.action_id: uniform_prob for spec in available},
            masked_repairs=(),
            used_cold_start=False,
        )

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Baseline does not adapt from rewards."""


class TryEverythingBaseline:
    """Tries available repair actions cheapest-first up to the time budget, then STOPs."""

    def __init__(self, *, time_budget_sec: float | None = None) -> None:
        self.time_budget_sec = time_budget_sec

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        if not available:
            return _stop_decision(available)
        if self.time_budget_sec is not None and context.time_used_sec >= self.time_budget_sec:
            return _stop_decision(available)

        repairs = [spec for spec in available if not spec.is_stop]
        if not repairs:
            return _stop_decision(available)

        ordered = sorted(repairs, key=_cost_key)
        chosen = ordered[0]
        scores = {spec.action_id: round(-_cost_key(spec)[0], 6) for spec in available}
        return ChooserDecision(
            selected_repair=chosen.action_id,
            expected_reward=0.0,
            arm_scores=scores,
            masked_repairs=(),
            used_cold_start=False,
        )

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Baseline does not adapt from rewards."""


class FixedPlaybookBaseline:
    """Deterministic Milestone 1 heuristic playbook baseline.

    Rules:
        - clean (severity == 0 and no failure flags) -> STOP
        - noisy_labels -> downweight_noise then drop_suspect_labels
        - subgroup_drop with suspect concentration -> resample_subgroup, else group_balance_oversample
        - data_shift -> threshold_postprocess then importance_reweight
    """

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        if not available:
            return _stop_decision(available)

        by_id = {spec.action_id: spec for spec in available}
        repairs = [spec for spec in available if not spec.is_stop]
        if not repairs:
            return _stop_decision(available)

        has_subgroup = get_context_feature_value(context, "flag_subgroup_drop") > 0.5
        has_noise = get_context_feature_value(context, "flag_noisy_labels") > 0.5
        has_shift = get_context_feature_value(context, "flag_data_shift") > 0.5
        if context.severity <= 0.0 and not (has_subgroup or has_noise or has_shift):
            return _stop_decision(available)

        noise_conc = get_context_feature_value(context, "noise_suspect_concentration")
        is_underrep = get_context_feature_value(context, "subgroup_underrepresented") > 0.5

        priority_ids: list[str]
        if has_subgroup and is_underrep and not has_noise:
            priority_ids = [
                "group_balance_oversample",
                "subgroup_reweight@2",
                "subgroup_reweight@2.0",
                "threshold_postprocess",
                "importance_reweight@clip10",
            ]
        elif context.failure_type == FailureType.NOISY_LABELS:
            priority_ids = [
                "downweight_noise@0.2",
                "downweight_noise@0.1",
                "downweight_noise@0.5",
                "drop_suspect_labels@1x",
                "drop_suspect_labels@1.0x",
                "drop_suspect_labels@0.5x",
            ]
        elif context.failure_type == FailureType.SUBGROUP_DROP:
            if noise_conc > 0.0 or has_noise:
                priority_ids = [
                    "resample_subgroup",
                    "resample_subgroup@downweight",
                    "group_balance_oversample",
                ]
            else:
                priority_ids = [
                    "group_balance_oversample",
                    "subgroup_reweight@2",
                    "subgroup_reweight@2.0",
                ]
        else:  # FailureType.DATA_SHIFT
            priority_ids = [
                "threshold_postprocess",
                "importance_reweight@clip10",
                "importance_reweight@clip5",
                "importance_reweight@clip20",
            ]

        for candidate_id in priority_ids:
            if candidate_id in by_id:
                scores = {spec.action_id: (1.0 if spec.action_id == candidate_id else 0.0) for spec in available}
                return ChooserDecision(
                    selected_repair=candidate_id,
                    expected_reward=0.0,
                    arm_scores=scores,
                    masked_repairs=(),
                    used_cold_start=False,
                )

        return _stop_decision(available)

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Playbook is static and does not adapt from rewards."""


class FixedPlaybookV2Baseline:
    """Diversified 3-attempt heuristic playbook (`fixed_playbook_v2`).

    Explores distinct repair mechanisms within `chooser_max_attempts=3`
    (noise: downweight -> drop -> threshold_postprocess; subgroup+noise: resample -> threshold_postprocess;
    underrepresented subgroup: oversample -> gentler reweight@1.5 -> threshold_postprocess).
    """

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        if not available:
            return _stop_decision(available)

        by_id = {spec.action_id: spec for spec in available}
        repairs = [spec for spec in available if not spec.is_stop]
        if not repairs:
            return _stop_decision(available)

        has_subgroup = get_context_feature_value(context, "flag_subgroup_drop") > 0.5
        has_noise = get_context_feature_value(context, "flag_noisy_labels") > 0.5
        has_shift = get_context_feature_value(context, "flag_data_shift") > 0.5
        if context.severity <= 0.0 and not (has_subgroup or has_noise or has_shift):
            return _stop_decision(available)

        noise_conc = get_context_feature_value(context, "noise_suspect_concentration")
        is_underrep = get_context_feature_value(context, "subgroup_underrepresented") > 0.5

        priority_ids: list[str]
        if has_subgroup and is_underrep and not has_noise:
            priority_ids = [
                "group_balance_oversample",
                "subgroup_reweight@1.5",
                "threshold_postprocess",
                "subgroup_reweight@2",
                "subgroup_reweight@2.0",
                "importance_reweight@clip10",
            ]
        elif context.failure_type == FailureType.NOISY_LABELS:
            priority_ids = [
                "downweight_noise@0.2",
                "drop_suspect_labels@1x",
                "drop_suspect_labels@1.0x",
                "threshold_postprocess",
                "downweight_noise@0.1",
                "downweight_noise@0.5",
                "drop_suspect_labels@0.5x",
            ]
        elif context.failure_type == FailureType.SUBGROUP_DROP:
            if noise_conc > 0.0 or has_noise:
                priority_ids = [
                    "resample_subgroup",
                    "threshold_postprocess",
                    "resample_subgroup@downweight",
                    "group_balance_oversample",
                    "downweight_noise@0.2",
                ]
            else:
                priority_ids = [
                    "group_balance_oversample",
                    "subgroup_reweight@1.5",
                    "threshold_postprocess",
                    "subgroup_reweight@2",
                    "subgroup_reweight@2.0",
                ]
        else:  # FailureType.DATA_SHIFT
            priority_ids = [
                "threshold_postprocess",
                "importance_reweight@clip10",
                "importance_reweight@clip5",
                "importance_reweight@clip20",
            ]

        for candidate_id in priority_ids:
            if candidate_id in by_id:
                scores = {spec.action_id: (1.0 if spec.action_id == candidate_id else 0.0) for spec in available}
                return ChooserDecision(
                    selected_repair=candidate_id,
                    expected_reward=0.0,
                    arm_scores=scores,
                    masked_repairs=(),
                    used_cold_start=False,
                )

        return _stop_decision(available)

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Playbook is static and does not adapt from rewards."""


class OracleBaseline:
    """Evaluation-only upper-bound baseline picking the highest-reward action from an outcome table."""

    def __init__(
        self,
        outcomes: dict[str, float] | Callable[[ChooserContext, Sequence[ActionSpec]], dict[str, float]],
    ) -> None:
        self._outcomes = outcomes

    def select_action(
        self,
        context: ChooserContext,
        available: Sequence[ActionSpec],
    ) -> ChooserDecision:
        if not available:
            return _stop_decision(available)

        reward_map = (
            self._outcomes(context, available) if callable(self._outcomes) else self._outcomes
        )
        best_spec = available[0]
        best_reward = -float("inf")
        scores: dict[str, float] = {}

        for spec in available:
            rew = 0.0 if spec.is_stop else float(reward_map.get(spec.action_id, -1.0))
            scores[spec.action_id] = round(rew, 6)
            if rew > best_reward + 1e-12:
                best_reward = rew
                best_spec = spec

        return ChooserDecision(
            selected_repair=best_spec.action_id,
            expected_reward=scores[best_spec.action_id],
            arm_scores=scores,
            masked_repairs=(),
            used_cold_start=False,
        )

    def update(
        self,
        context: ChooserContext,
        action: str | ActionSpec,
        reward: float,
    ) -> None:
        """Oracle relies on precomputed outcome tables."""
