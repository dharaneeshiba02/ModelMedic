"""Fixed-length numeric context feature builder for the Smart Chooser.

Why isolation rules apply here:
    Reads aggregate diagnosis signals, model metadata, and TRAIN/VALIDATION manifest
    summary statistics only. Held-out verification splits are never accessed or listed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from modelmedic.chooser.interface import build_action_catalog
from modelmedic.data.settings_loader import AppSettings
from modelmedic.types import (
    AdapterLevel,
    ChooserContext,
    Diagnosis,
    FailureType,
    Finding,
    ModelMetadata,
    PublicSplitManifest,
    SplitManifest,
    SplitName,
)

CONTEXT_FEATURE_VERSION = "1.1"

_MODEL_FAMILIES: tuple[str, ...] = (
    "sklearn",
    "xgboost",
    "lightgbm",
    "catboost",
    "mlp",
    "onnx",
)

DEFAULT_REPAIR_ACTION_IDS: tuple[str, ...] = tuple(
    spec.action_id for spec in build_action_catalog() if not spec.is_stop
)

CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "flag_subgroup_drop",
    "flag_noisy_labels",
    "flag_data_shift",
    "max_severity",
    "affected_group_size_frac",
    "subgroup_underrepresented",
    "min_representation_ratio_norm",
    "shift_explained_by_group_composition",
    "estimated_noise_rate",
    "noise_suspect_concentration",
    "max_psi_norm",
    "domain_auc",
    *(f"family_{fam}" for fam in _MODEL_FAMILIES),
    "is_refittable",
    "log10_train_rows_norm",
    "n_features_norm",
    "class_imbalance",
    "normalized_time_used",
    *(f"tried_{action_id}" for action_id in DEFAULT_REPAIR_ACTION_IDS),
)

_FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CONTEXT_FEATURE_NAMES)}


def get_context_feature_value(context: ChooserContext, feature_name: str) -> float:
    """Safely look up a named scalar feature from `context.feature_vector`."""
    idx = _FEATURE_INDEX[feature_name]
    if idx >= len(context.feature_vector):
        return 0.0
    return float(context.feature_vector[idx])


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def _compute_train_class_imbalance(manifest: PublicSplitManifest | SplitManifest) -> float:
    """Compute class imbalance ratio in [0, 1] strictly from TRAIN class counts."""
    train_split = manifest.splits.get(SplitName.TRAIN)
    if train_split is None or len(train_split.class_counts) < 2:
        return 0.0
    counts = [c for c in train_split.class_counts.values() if c > 0]
    if len(counts) < 2:
        return 0.0
    max_c = max(counts)
    min_c = min(counts)
    if max_c <= 0:
        return 0.0
    return _clamp01(1.0 - (min_c / max_c))


def build_context_vector(
    diagnosis: Diagnosis,
    metadata: ModelMetadata,
    manifest: PublicSplitManifest | SplitManifest,
    time_used: float,
    tried: Sequence[str] = (),
    *,
    settings: AppSettings | None = None,
    time_cap_sec: float | None = None,
) -> ChooserContext:
    """Build a deterministic, fixed-length numeric `ChooserContext` from TRAIN/VALIDATION only."""
    findings = diagnosis.findings
    findings_by_type: dict[FailureType, list[Finding]] = {}
    for f in findings:
        findings_by_type.setdefault(f.failure_type, []).append(f)

    flag_subgroup = 1.0 if FailureType.SUBGROUP_DROP in findings_by_type else 0.0
    flag_noise = 1.0 if FailureType.NOISY_LABELS in findings_by_type else 0.0
    flag_shift = 1.0 if FailureType.DATA_SHIFT in findings_by_type else 0.0

    primary_failure = findings[0].failure_type if findings else FailureType.SUBGROUP_DROP
    max_severity = _clamp01(max((float(f.severity) for f in findings), default=0.0))

    n_train = manifest.row_counts.get(SplitName.TRAIN.value, 0)
    n_val = manifest.row_counts.get(SplitName.VALIDATION.value, 0)
    if n_train <= 0 and SplitName.TRAIN in manifest.splits:
        n_train = manifest.splits[SplitName.TRAIN].row_count
    if n_val <= 0 and SplitName.VALIDATION in manifest.splits:
        n_val = manifest.splits[SplitName.VALIDATION].row_count

    affected_group_size = 0
    if FailureType.SUBGROUP_DROP in findings_by_type:
        sg_finding = findings_by_type[FailureType.SUBGROUP_DROP][0]
        affected_group_size = round(float(sg_finding.evidence_numbers.get("group_size", sg_finding.sample_size)))
    elif findings and findings[0].affected_group is not None:
        affected_group_size = findings[0].sample_size
    affected_group_size = max(0, affected_group_size)
    affected_group_frac = _clamp01(affected_group_size / max(1, n_val))

    subgroup_underrep = 0.0
    min_rep_ratio = 1.0
    if FailureType.SUBGROUP_DROP in findings_by_type:
        ratios: list[float] = []
        for sg_f in findings_by_type[FailureType.SUBGROUP_DROP]:
            if float(sg_f.evidence_numbers.get("underrepresented_in_training", 0.0)) > 0.5:
                subgroup_underrep = 1.0
            if "representation_ratio" in sg_f.evidence_numbers:
                ratios.append(float(sg_f.evidence_numbers["representation_ratio"]))
        if ratios:
            min_rep_ratio = min(ratios)
    if diagnosis.structured_evidence.get("has_underrepresented_group"):
        subgroup_underrep = 1.0
    if "min_representation_ratio" in diagnosis.structured_evidence:
        min_rep_ratio = float(diagnosis.structured_evidence["min_representation_ratio"])
    min_rep_ratio_norm = _clamp01(min_rep_ratio / 2.0)
    shift_explained = 1.0 if diagnosis.structured_evidence.get("shift_explained_by_group_composition") else 0.0

    est_noise_rate = 0.0
    noise_concentration = 0.0
    if FailureType.NOISY_LABELS in findings_by_type:
        nf = findings_by_type[FailureType.NOISY_LABELS][0]
        est_noise_rate = _clamp01(float(nf.evidence_numbers.get("estimated_noise_rate", nf.severity)))
        noise_concentration = _clamp01(
            float(nf.evidence_numbers.get("suspect_group_concentration", 0.0))
        )

    max_psi_norm = 0.0
    domain_auc = 0.5
    if FailureType.DATA_SHIFT in findings_by_type:
        sf = findings_by_type[FailureType.DATA_SHIFT][0]
        raw_psi = float(sf.evidence_numbers.get("max_psi", 0.0))
        max_psi_norm = _clamp01(max(0.0, raw_psi) / 5.0)
        domain_auc = _clamp01(float(sf.evidence_numbers.get("domain_auc", 0.5)))

    family_one_hot = [1.0 if metadata.model_family == fam else 0.0 for fam in _MODEL_FAMILIES]
    is_refittable = 1.0 if metadata.adapter_level == AdapterLevel.REFITTABLE else 0.0

    log_rows = round(math.log10(max(1, n_train + n_val)), 6)
    log10_train_norm = _clamp01(math.log10(max(1, n_train)) / 6.0)

    n_features = len(metadata.feature_names) if metadata.feature_names else 0
    if n_features <= 0 and FailureType.DATA_SHIFT in findings_by_type:
        n_features = round(float(findings_by_type[FailureType.DATA_SHIFT][0].evidence_numbers.get("n_features_checked", 0)))
    if n_features <= 0:
        n_features = max(1, len(diagnosis.feature_importance))
    n_features_norm = _clamp01(math.log1p(n_features) / math.log1p(1000))

    class_imbalance = _compute_train_class_imbalance(manifest)

    resolved_cap = (
        float(time_cap_sec)
        if time_cap_sec is not None and time_cap_sec > 0.0
        else (float(settings.stop_time_cap_sec) if settings is not None else 1800.0)
    )
    resolved_time = max(0.0, float(time_used))
    normalized_time_used = _clamp01(resolved_time / max(1e-6, resolved_cap))

    tried_tuple = tuple(tried)
    tried_set = set(tried_tuple)
    tried_mask = [1.0 if action_id in tried_set else 0.0 for action_id in DEFAULT_REPAIR_ACTION_IDS]

    raw_vec = [
        1.0,
        flag_subgroup,
        flag_noise,
        flag_shift,
        max_severity,
        affected_group_frac,
        subgroup_underrep,
        min_rep_ratio_norm,
        shift_explained,
        est_noise_rate,
        noise_concentration,
        max_psi_norm,
        domain_auc,
        *family_one_hot,
        is_refittable,
        log10_train_norm,
        n_features_norm,
        class_imbalance,
        normalized_time_used,
        *tried_mask,
    ]
    vec = tuple(round(float(v), 6) for v in raw_vec)
    arr = np.asarray(vec, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Context feature_vector contains non-finite values.")
    if len(vec) != len(CONTEXT_FEATURE_NAMES):
        raise AssertionError(
            f"Feature vector length mismatch: expected {len(CONTEXT_FEATURE_NAMES)}, got {len(vec)}."
        )

    return ChooserContext(
        failure_type=primary_failure,
        severity=max_severity,
        affected_group_size=affected_group_size,
        model_family=metadata.model_family,
        adapter_level=metadata.adapter_level,
        log_rows=log_rows,
        n_features=n_features,
        class_imbalance=class_imbalance,
        time_used_sec=resolved_time,
        tried_repairs=tried_tuple,
        feature_vector=vec,
    )
