"""Failure detectors for ModelMedic (Milestone 2).

Why VAULT and TEST rules apply here:
    Detectors inspect only TRAIN and VALIDATION splits through `PublicSplitManifest`.
    They never request `VaultAccess`, never read vault or test index files,
    and never touch vault or test rows.
"""

from modelmedic.detectors.noise_detector import (
    LOWER_CONFIDENCE_MARKER,
    NoiseInspectionResult,
    detect_noisy_labels,
    inspect_noisy_labels,
)
from modelmedic.detectors.subgroup_detector import (
    GroupEvaluation,
    SubgroupInspectionResult,
    detect_subgroup_drop,
    inspect_subgroups,
)

__all__ = [
    "GroupEvaluation",
    "LOWER_CONFIDENCE_MARKER",
    "NoiseInspectionResult",
    "SubgroupInspectionResult",
    "detect_noisy_labels",
    "detect_subgroup_drop",
    "inspect_noisy_labels",
    "inspect_subgroups",
]
