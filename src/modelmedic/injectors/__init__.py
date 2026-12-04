"""Controlled failure injectors for ModelMedic benchmark evaluation."""

from modelmedic.injectors.data_shift import inject_data_shift
from modelmedic.injectors.noisy_labels import inject_noisy_labels
from modelmedic.injectors.subgroup_drop import (
    inject_subgroup_drop,
    inject_subgroup_underrepresented,
)

__all__ = [
    "inject_data_shift",
    "inject_noisy_labels",
    "inject_subgroup_drop",
    "inject_subgroup_underrepresented",
]
