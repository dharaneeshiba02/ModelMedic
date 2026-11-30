"""Tests for shared frozen/Pydantic types in modelmedic.types."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from modelmedic.types import (
    AdapterLevel,
    DatasetBundle,
    DatasetSettings,
    FailureType,
    ModelMetadata,
    RunEvent,
    RunEventType,
    SplitInfo,
    SplitManifest,
    SplitName,
    TaskType,
)


def test_split_name_values() -> None:
    assert [s.value for s in SplitName] == ["train", "validation", "vault", "test"]


def test_types_are_frozen() -> None:
    info = SplitInfo(
        split_name=SplitName.TRAIN,
        row_count=100,
        index_path=Path("train_idx.parquet"),
        class_counts={"0": 50, "1": 50},
    )
    with pytest.raises(ValidationError):
        info.row_count = 200  # type: ignore[misc]


def test_dataset_bundle_and_manifest_lookup() -> None:
    settings = DatasetSettings(
        target_column="y",
        sensitive_columns=["sex"],
        task_type=TaskType.CLASSIFICATION,
    )
    manifest = SplitManifest(
        dataset_id="ds_1",
        parquet_path=Path("data.parquet"),
        train_idx_path=Path("train.parquet"),
        val_idx_path=Path("val.parquet"),
        vault_idx_path=Path("vault.parquet"),
        test_idx_path=Path("test.parquet"),
        row_counts={"train": 60, "validation": 15, "vault": 10, "test": 15},
        ratios=(0.60, 0.15, 0.10, 0.15),
        seed=42,
        content_hash="abc123",
    )
    bundle = DatasetBundle(
        dataset_id="ds_1",
        parquet_path=Path("data.parquet"),
        settings=settings,
        manifest=manifest,
        schema_columns=["x1", "sex", "y"],
    )
    assert bundle.manifest is not None
    assert bundle.manifest.index_path_for(SplitName.VAULT) == Path("vault.parquet")


def test_model_metadata_and_run_event() -> None:
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        library_versions={"scikit-learn": "1.9.1"},
    )
    assert meta.adapter_level == AdapterLevel.REFITTABLE
    assert FailureType.SUBGROUP_DROP.value == "subgroup_drop"

    ev = RunEvent(
        run_id=1,
        seq_no=1,
        agent="System",
        event_type=RunEventType.RUN_STARTED,
        status_text="Run #1 started",
    )
    assert ev.seq_no == 1
