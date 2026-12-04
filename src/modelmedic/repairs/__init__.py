"""Repair interfaces, registry, and failure-specific repair strategies."""

from modelmedic.repairs.base import BaseRepair
from modelmedic.repairs.blackbox_repairs import (
    ThresholdAdjustedAdapter,
    ThresholdPostProcessRepair,
)
from modelmedic.repairs.noise_repairs import (
    DownweightNoiseRepair,
    DropSuspectLabelsRepair,
    RelabelHighConfRepair,
    ResampleSubgroupRepair,
)
from modelmedic.repairs.registry import DEFAULT_REGISTRY, RepairRegistry, register_repair
from modelmedic.repairs.runner import (
    BaselineValidationState,
    RepairRunState,
    clear_run_state,
    execute_repair,
    score_candidate_on_validation,
)
from modelmedic.repairs.shift_repairs import ImportanceReweightRepair, compute_importance_weights
from modelmedic.repairs.subgroup_repairs import GroupBalanceRepair, SubgroupReweightRepair

__all__ = [
    "BaseRepair",
    "BaselineValidationState",
    "DEFAULT_REGISTRY",
    "DownweightNoiseRepair",
    "DropSuspectLabelsRepair",
    "GroupBalanceRepair",
    "ImportanceReweightRepair",
    "RelabelHighConfRepair",
    "RepairRegistry",
    "RepairRunState",
    "ResampleSubgroupRepair",
    "SubgroupReweightRepair",
    "ThresholdAdjustedAdapter",
    "ThresholdPostProcessRepair",
    "clear_run_state",
    "compute_importance_weights",
    "execute_repair",
    "register_repair",
    "score_candidate_on_validation",
]
