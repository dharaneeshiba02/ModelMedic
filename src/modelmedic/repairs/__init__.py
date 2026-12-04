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
from modelmedic.repairs.shift_repairs import ImportanceReweightRepair, compute_importance_weights
from modelmedic.repairs.subgroup_repairs import GroupBalanceRepair, SubgroupReweightRepair

__all__ = [
    "BaseRepair",
    "DEFAULT_REGISTRY",
    "DownweightNoiseRepair",
    "DropSuspectLabelsRepair",
    "GroupBalanceRepair",
    "ImportanceReweightRepair",
    "RelabelHighConfRepair",
    "RepairRegistry",
    "ResampleSubgroupRepair",
    "SubgroupReweightRepair",
    "ThresholdAdjustedAdapter",
    "ThresholdPostProcessRepair",
    "compute_importance_weights",
    "register_repair",
]
