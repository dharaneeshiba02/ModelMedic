"""Tests for B6: ModelAdapter base class contracts, input validation, and proba normalization."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from modelmedic.adapters.base import (
    AdapterCapabilityError,
    AdapterInputError,
    ModelAdapter,
)
from modelmedic.types import AdapterLevel, ModelMetadata, TaskType


class _DummyBlackBox(ModelAdapter):
    def __init__(self, feature_names: list[str] | None = None) -> None:
        super().__init__(
            ModelMetadata(
                model_family="xgboost",
                adapter_level=AdapterLevel.BLACK_BOX,
                task_type=TaskType.CLASSIFICATION,
                source_path=Path("dummy.json"),
                file_hash="deadbeef",
                library_version="3.4.1",
                feature_names=feature_names,
            )
        )
        self._classes = np.array(["neg", "pos"])

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return 2

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        # Simulate a binary booster returning 1D probabilities
        p_pos = 1.0 / (1.0 + np.exp(-df.iloc[:, 0].to_numpy()))
        return self._normalize_proba(p_pos, len(df))


def test_black_box_adapter_normalizes_binary_proba_and_blocks_fit() -> None:
    adapter = _DummyBlackBox(feature_names=["f1", "f2"])
    df = pd.DataFrame({"f1": [0.0, 2.0, -2.0], "f2": [1.0, 1.0, 1.0]})

    proba = adapter.predict_proba(df)
    assert proba.shape == (3, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)

    preds = adapter.predict(pl.from_pandas(df))
    assert list(preds) == ["neg", "pos", "neg"]

    with pytest.raises(AdapterCapabilityError, match="BLACK_BOX"):
        adapter.fit(df, np.array([0, 1, 0]))

    with pytest.raises(AdapterCapabilityError):
        adapter.clone_unfitted()


def test_adapter_input_validation_errors() -> None:
    adapter = _DummyBlackBox(feature_names=["f1", "f2"])

    with pytest.raises(AdapterInputError, match="Expected 2 features"):
        adapter.predict_proba(pd.DataFrame({"f1": [1.0]}))

    with pytest.raises(AdapterInputError, match="Feature name mismatch"):
        adapter.predict_proba(pd.DataFrame({"f1": [1.0], "wrong": [2.0]}))
