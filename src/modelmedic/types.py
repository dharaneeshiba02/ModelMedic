"""Shared frozen/Pydantic types for ModelMedic (RECLAIM)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SplitName(StrEnum):
    """Canonical four-way dataset split names.

    VAULT is strictly reserved for one final accept/reject check per run by the Verifier
    and must never be used to choose or tune repairs.
    """

    TRAIN = "train"
    VALIDATION = "validation"
    VAULT = "vault"
    TEST = "test"


class TaskType(StrEnum):
    """Supported supervised tabular task types."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class AdapterLevel(StrEnum):
    """Capability level of a ModelAdapter."""

    BLACK_BOX = "black_box"
    REFITTABLE = "refittable"


class FailureType(StrEnum):
    """Core failure types targeted in Milestone 1."""

    SUBGROUP_DROP = "subgroup_drop"
    NOISY_LABELS = "noisy_labels"
    DATA_SHIFT = "data_shift"


class SplitInfo(BaseModel):
    """Metadata for a single dataset split."""

    model_config = ConfigDict(frozen=True)

    split_name: SplitName
    row_count: int = Field(ge=0)
    index_path: Path
    class_counts: dict[str, int] = Field(default_factory=dict)


class DatasetSettings(BaseModel):
    """Dataset-level configuration provided with an input dataset."""

    model_config = ConfigDict(frozen=True)

    target_column: str = Field(min_length=1)
    sensitive_columns: list[str] = Field(default_factory=list)
    task_type: TaskType = TaskType.CLASSIFICATION
    positive_label: Any = 1
    id_column: str | None = None


class SplitManifest(BaseModel):
    """Persistent manifest describing a deterministic four-way split."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    parquet_path: Path
    train_idx_path: Path
    val_idx_path: Path
    vault_idx_path: Path
    test_idx_path: Path
    row_counts: dict[str, int]
    ratios: tuple[float, float, float, float]
    seed: int
    content_hash: str
    splits: dict[SplitName, SplitInfo] = Field(default_factory=dict)

    def index_path_for(self, split_name: SplitName) -> Path:
        """Return the row-ID Parquet path for the given split."""
        mapping = {
            SplitName.TRAIN: self.train_idx_path,
            SplitName.VALIDATION: self.val_idx_path,
            SplitName.VAULT: self.vault_idx_path,
            SplitName.TEST: self.test_idx_path,
        }
        return mapping[split_name]


class PublicSplitManifest(BaseModel):
    """Non-Verifier split manifest view omitting vault_idx_path (software guard)."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    parquet_path: Path
    train_idx_path: Path
    val_idx_path: Path
    test_idx_path: Path
    row_counts: dict[str, int]
    ratios: tuple[float, float, float, float]
    seed: int
    content_hash: str
    splits: dict[SplitName, SplitInfo] = Field(default_factory=dict)


class DatasetBundle(BaseModel):
    """Top-level immutable bundle passed between data, adapter, and injector layers."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    parquet_path: Path
    settings: DatasetSettings
    manifest: SplitManifest | None = None
    schema_columns: list[str] = Field(default_factory=list)


class ModelMetadata(BaseModel):
    """Metadata captured when loading a model through a ModelAdapter."""

    model_config = ConfigDict(frozen=True)

    model_family: Literal["sklearn", "xgboost", "lightgbm", "catboost", "mlp", "onnx"]
    adapter_level: AdapterLevel
    task_type: TaskType
    source_path: Path | None = None
    file_hash: str | None = None
    library_version: str | None = None
    library_versions: dict[str, str] = Field(default_factory=dict)
    version_warnings: list[str] = Field(default_factory=list)
    feature_names: list[str] | None = None


class InjectionGroundTruth(BaseModel):
    """Ground-truth record of a synthetic failure injection for later detector scoring."""

    model_config = ConfigDict(frozen=True)

    failure_type: FailureType
    severity: float = Field(ge=0.0, le=1.0)
    seed: int
    affected_splits: list[SplitName]
    details: dict[str, Any] = Field(default_factory=dict)


class InjectionResult(BaseModel):
    """Output returned by every failure injector."""

    model_config = ConfigDict(frozen=True)

    manifest: SplitManifest
    ground_truth: InjectionGroundTruth
    split_parquet_overrides: dict[SplitName, Path] = Field(default_factory=dict)


class RunEventType(StrEnum):
    """Typed backend events streamed via SSE and persisted in steps."""

    RUN_STARTED = "run_started"
    DETECTOR_PROGRESS = "detector_progress"
    DETECTOR_RESULT = "detector_result"
    DIAGNOSTIC_RESULT = "diagnostic_result"
    CHOOSER_SELECTED = "chooser_selected"
    REPAIR_STARTED = "repair_started"
    REPAIR_ATTEMPT_RESULT = "repair_attempt_result"
    VERIFIER_RESULT = "verifier_result"
    STOP_TRIGGERED = "stop_triggered"
    RUN_FINISHED = "run_finished"
    RUN_FAILED = "run_failed"


class RunEvent(BaseModel):
    """Real backend event payload shared by FastAPI SSE and frontend."""

    model_config = ConfigDict(frozen=True)

    run_id: int
    seq_no: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    agent: str
    event_type: RunEventType
    status_text: str
    progress: dict[str, int] | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ConfidenceInterval(BaseModel):
    """Confidence interval for a metric or performance gap."""

    model_config = ConfigDict(frozen=True)

    lower: float
    upper: float
    level: float = Field(default=0.95, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> ConfidenceInterval:
        if self.lower > self.upper:
            raise ValueError(f"ConfidenceInterval lower ({self.lower}) must be <= upper ({self.upper}).")
        return self


class Finding(BaseModel):
    """Structured failure-detection finding (no vault paths or vault rows)."""

    model_config = ConfigDict(frozen=True)

    failure_type: FailureType
    affected_group: str | None = None
    affected_columns: tuple[str, ...] = ()
    evidence_numbers: dict[str, float]
    severity: float = Field(ge=0.0, le=1.0)
    sample_size: int = Field(ge=1)
    confidence_interval: ConfidenceInterval
    used_sampling: bool = False
    suspect_row_ids: tuple[int, ...] = ()
    per_class_rates: dict[str, float] = Field(default_factory=dict)
    suspect_concentration_group: str | None = None
    notes: str = ""

    @field_validator("evidence_numbers")
    @classmethod
    def _require_evidence(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("Finding.evidence_numbers must contain at least one numeric metric.")
        return value


class Diagnosis(BaseModel):
    """Ranked diagnostic findings plus structured feature/group/error evidence."""

    model_config = ConfigDict(frozen=True)

    findings: tuple[Finding, ...] = ()
    feature_importance: dict[str, float] = Field(default_factory=dict)
    per_group_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    error_patterns: dict[str, Any] = Field(default_factory=dict)
    structured_evidence: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_ranked(self) -> Diagnosis:
        severities = [f.severity for f in self.findings]
        if severities != sorted(severities, reverse=True):
            raise ValueError("Diagnosis.findings must be ranked by severity descending.")
        return self


class RepairStatus(StrEnum):
    """Outcome status of a single repair execution."""

    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"


class RepairAction(BaseModel):
    """Specification of a candidate repair action."""

    model_config = ConfigDict(frozen=True)

    repair_name: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    target_failure: FailureType
    required_model_level: AdapterLevel


class RepairResult(BaseModel):
    """Outcome of applying a RepairAction (scored on VALIDATION only)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    repair_name: str = Field(min_length=1)
    candidate_adapter: Any | None = Field(default=None, exclude=True)
    target_val_metrics: dict[str, float] = Field(default_factory=dict)
    overall_val_metrics: dict[str, float] = Field(default_factory=dict)
    per_group_val_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    time_cost_sec: float = Field(ge=0.0)
    what_changed: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    status: RepairStatus
    reason: str = ""

    @model_validator(mode="after")
    def _check_status_consistency(self) -> RepairResult:
        if self.status in {RepairStatus.FAILED, RepairStatus.SKIPPED} and not self.reason.strip():
            raise ValueError(f"RepairResult with status='{self.status}' must include a non-empty reason.")
        return self


class VerificationResult(BaseModel):
    """Deterministic VAULT verification decision (never produced by an LLM)."""

    model_config = ConfigDict(frozen=True)

    accepted: bool
    reason: str = Field(min_length=1)
    targeted_gain: float
    harm_elsewhere: float
    confidence_interval: ConfidenceInterval
    run_id: str = Field(min_length=1)
    thresholds_used: dict[str, float]
    vault_before: dict[str, float] = Field(default_factory=dict)
    vault_after: dict[str, float] = Field(default_factory=dict)
    cached: bool = False


class ChooserContext(BaseModel):
    """Structured context features passed into the Smart Chooser (TRAIN and VALIDATION only)."""

    model_config = ConfigDict(frozen=True)

    failure_type: FailureType
    severity: float = Field(ge=0.0, le=1.0)
    affected_group_size: int = Field(ge=0)
    model_family: str = Field(min_length=1)
    adapter_level: AdapterLevel
    log_rows: float = Field(ge=0.0)
    n_features: int = Field(ge=1)
    class_imbalance: float = Field(ge=0.0, le=1.0)
    time_used_sec: float = Field(ge=0.0)
    tried_repairs: tuple[str, ...] = ()
    feature_vector: tuple[float, ...] = ()


class ChooserDecision(BaseModel):
    """Output decision returned by the Smart Chooser or baseline strategy."""

    model_config = ConfigDict(frozen=True)

    selected_repair: str = Field(min_length=1)
    expected_reward: float
    arm_scores: dict[str, float] = Field(default_factory=dict)
    masked_repairs: tuple[str, ...] = ()
    used_cold_start: bool = False
    chooser_version_id: int | None = None


class PipelineStatus(StrEnum):
    """Terminal status of `run_repair_pipeline`."""

    ACCEPTED_AWAITING_APPROVAL = "ACCEPTED_AWAITING_APPROVAL"
    NO_SAFE_REPAIR_ORIGINAL_KEPT = "NO_SAFE_REPAIR_ORIGINAL_KEPT"
    NO_FAILURE_DETECTED = "NO_FAILURE_DETECTED"
    CRITIC_VETO = "CRITIC_VETO"
    FAILED = "FAILED"


class PipelineAttempt(BaseModel):
    """Summary of one repair attempt inside `run_repair_pipeline`."""

    model_config = ConfigDict(frozen=True)

    action_id: str = Field(min_length=1)
    repair_name: str = Field(min_length=1)
    status: RepairStatus
    time_cost_sec: float = Field(ge=0.0)
    reward: float
    val_targeted_delta: float = 0.0
    val_overall_delta: float = 0.0
    reason: str = ""


class PipelineResult(BaseModel):
    """Structured end-to-end outcome returned by `run_repair_pipeline`."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(min_length=1)
    status: PipelineStatus
    findings: tuple[Finding, ...] = ()
    diagnosis_summary: dict[str, Any] = Field(default_factory=dict)
    attempts: tuple[PipelineAttempt, ...] = ()
    submitted_candidate_id: str | None = None
    verification_result: VerificationResult | None = None
    stop_reason: str = ""
    total_time_sec: float = Field(ge=0.0)
    chooser_used: str = ""
    mlflow_run_id: str | None = None
    best_candidate_adapter: Any = Field(default=None, exclude=True)
