"""Abstract ModelAdapter base class, capability levels, and adapter exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from modelmedic.types import AdapterLevel, ModelMetadata


class AdapterError(Exception):
    """Base exception for all model adapter errors."""


class AdapterCapabilityError(AdapterError):
    """Raised when a BLACK_BOX adapter is asked to perform a REFITTABLE-only operation."""


class AdapterInputError(AdapterError):
    """Raised when input features have the wrong column count or column names."""


class UnsafeModelFileError(AdapterError):
    """Raised when loading an unverified pickle/joblib file without trust_pickle=True."""


class UnsupportedModelError(AdapterError):
    """Raised for unsupported model families, extensions, or out-of-scope tasks (e.g. regression)."""


class ModelLoadError(AdapterError):
    """Raised when a model file is missing, oversized, a URL, corrupt, or truncated."""


class ModelAdapter(ABC):
    """Unified interface wrapping a trained tabular classification model.

    Never mutates the original loaded model: refitting produces a new fitted
    clone so the original model remains intact for comparison and rollback.
    """

    def __init__(self, metadata: ModelMetadata) -> None:
        self.metadata = metadata

    @property
    def family(self) -> str:
        """Model family identifier (e.g. 'sklearn', 'xgboost', 'lightgbm', 'catboost')."""
        return self.metadata.model_family

    @property
    def capability_level(self) -> AdapterLevel:
        """Whether this adapter is BLACK_BOX or REFITTABLE."""
        return self.metadata.adapter_level

    @property
    @abstractmethod
    def classes_(self) -> np.ndarray:
        """Ordered 1D array of class labels matching `predict_proba` columns."""

    @property
    @abstractmethod
    def n_features(self) -> int:
        """Expected number of input feature columns."""

    @property
    def feature_names(self) -> list[str] | None:
        """Optional ordered list of expected feature column names."""
        return self.metadata.feature_names

    def _validate_input(self, X: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
        """Convert Polars/Pandas input to DataFrame and verify feature count and names."""
        df = X.to_pandas() if isinstance(X, pl.DataFrame) else X
        if not isinstance(df, pd.DataFrame):
            raise AdapterInputError(f"Expected pandas or polars DataFrame, got {type(X).__name__}.")

        got_cols = list(df.columns)
        if len(got_cols) != self.n_features:
            raise AdapterInputError(
                f"Expected {self.n_features} features ({self.feature_names}), "
                f"but received {len(got_cols)} columns ({got_cols})."
            )

        expected_names = self.feature_names
        if expected_names is not None:
            if set(got_cols) != set(expected_names):
                raise AdapterInputError(
                    f"Feature name mismatch: expected {expected_names}, "
                    f"but received {got_cols}."
                )
            if got_cols != expected_names:
                df = df[expected_names]

        return df

    def _normalize_proba(self, raw_proba: np.ndarray, n_rows: int) -> np.ndarray:
        """Ensure predict_proba output has shape (n_rows, n_classes) with rows summing to 1."""
        arr = np.asarray(raw_proba, dtype=np.float64)
        n_classes = len(self.classes_)

        if arr.ndim == 1:
            if n_classes != 2:
                raise AdapterError(
                    f"Received 1D probability array of shape {arr.shape} for {n_classes} classes."
                )
            arr = np.column_stack([1.0 - arr, arr])
        elif arr.ndim == 2 and arr.shape[1] == 1 and n_classes == 2:
            p1 = arr[:, 0]
            arr = np.column_stack([1.0 - p1, p1])

        if arr.shape != (n_rows, n_classes):
            raise AdapterError(
                f"Normalized predict_proba shape {arr.shape} does not match expected "
                f"({n_rows}, {n_classes})."
            )

        arr = np.clip(arr, 0.0, 1.0)
        row_sums = arr.sum(axis=1, keepdims=True)
        # Guard against zero-sum rows while keeping valid probabilities unchanged
        safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
        return arr / safe_sums

    @abstractmethod
    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        """Return predicted class labels in `classes_` domain."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        """Return class probabilities of shape (n_rows, n_classes) in `classes_` order."""

    def clone_unfitted(self) -> ModelAdapter:
        """Return an unfitted clone of this adapter without modifying the original."""
        raise AdapterCapabilityError(
            f"Adapter '{self.family}' has capability_level={self.capability_level.value} "
            "and does not support clone_unfitted()."
        )

    def fit(
        self,
        X: pd.DataFrame | pl.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> ModelAdapter:
        """Fit a clone on (X, y, sample_weight) and return a new adapter without mutating self."""
        raise AdapterCapabilityError(
            f"Adapter '{self.family}' has capability_level={self.capability_level.value} "
            "and does not support refitting (BLACK_BOX models cannot be refitted)."
        )

    def save(self, path: Path) -> None:
        """Persist the wrapped model to disk."""
        raise AdapterCapabilityError(
            f"Adapter '{self.family}' does not support saving in its current capability level."
        )
