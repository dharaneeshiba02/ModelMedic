"""Shared frozen/Pydantic types for ModelMedic (RECLAIM)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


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
