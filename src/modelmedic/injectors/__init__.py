"""Controlled failure injectors for ModelMedic benchmark evaluation."""

from modelmedic.injectors.data_shift import inject_data_shift, inject_data_shift_tilt
from modelmedic.injectors.noisy_labels import (
    inject_noisy_labels,
    inject_noisy_labels_asymmetric,
)
from modelmedic.injectors.subgroup_drop import (
    inject_subgroup_drop,
    inject_subgroup_underrepresented,
)

__all__ = [
    "inject_data_shift",
    "inject_data_shift_tilt",
    "inject_noisy_labels",
    "inject_noisy_labels_asymmetric",
    "inject_subgroup_drop",
    "inject_subgroup_underrepresented",
]
