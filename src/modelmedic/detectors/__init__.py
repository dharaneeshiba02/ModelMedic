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
from modelmedic.detectors.scoring import (
    DetectorScenario,
    DetectorScoreSummary,
    build_detector_scenario_grid,
    format_detector_score_summary,
    score_detectors,
    summarize_detector_scores,
)
from modelmedic.detectors.shift_detector import (
    FeatureShiftReport,
    ShiftInspectionResult,
    detect_data_shift,
    inspect_data_shift,
)
from modelmedic.detectors.subgroup_detector import (
    GroupEvaluation,
    SubgroupInspectionResult,
    detect_subgroup_drop,
    inspect_subgroups,
)

__all__ = [
    "DetectorScenario",
    "DetectorScoreSummary",
    "FeatureShiftReport",
    "GroupEvaluation",
    "LOWER_CONFIDENCE_MARKER",
    "NoiseInspectionResult",
    "ShiftInspectionResult",
    "SubgroupInspectionResult",
    "build_detector_scenario_grid",
    "detect_data_shift",
    "detect_noisy_labels",
    "detect_subgroup_drop",
    "format_detector_score_summary",
    "inspect_data_shift",
    "inspect_noisy_labels",
    "inspect_subgroups",
    "score_detectors",
    "summarize_detector_scores",
]
