"""scikit-learn classifier and Pipeline adapter (REFITTABLE)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import sklearn
from sklearn.base import BaseEstimator, clone, is_regressor
from sklearn.pipeline import Pipeline

from modelmedic.adapters.base import (
    AdapterCapabilityError,
    ModelAdapter,
    UnsupportedModelError,
)
from modelmedic.types import AdapterLevel, ModelMetadata, TaskType


class SklearnAdapter(ModelAdapter):
    """REFITTABLE adapter for fitted scikit-learn classifiers and Pipelines."""

    def __init__(self, model: BaseEstimator, metadata: ModelMetadata) -> None:
        if is_regressor(model):
            raise UnsupportedModelError(
                f"Regressor '{type(model).__name__}' is not supported: regression is outside M1 scope."
            )
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise UnsupportedModelError(
                f"Estimator '{type(model).__name__}' must be a fitted classifier with "
                "`predict_proba` and `classes_`."
            )
        super().__init__(metadata)
        self._model = model
        self._classes = np.asarray(model.classes_)
        n_feat = getattr(model, "n_features_in_", None)
        if n_feat is None:
            raise UnsupportedModelError(
                f"Estimator '{type(model).__name__}' has no `n_features_in_` attribute; "
                "ensure it is fitted on tabular data."
            )
        self._n_features = int(n_feat)

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return self._n_features

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        return np.asarray(self._model.predict(df))

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        raw = self._model.predict_proba(df)
        return self._normalize_proba(raw, len(df))

    def clone_unfitted(self) -> SklearnAdapter:
        """Return an unfitted clone wrapper; `fit()` will return a new fitted adapter."""
        unfitted_est = clone(self._model)
        return _UnfittedSklearnAdapter(unfitted_est, self.metadata, self._n_features)

    def fit(
        self,
        X: pd.DataFrame | pl.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> SklearnAdapter:
        """Clone the underlying estimator, fit on (X, y, sample_weight), and return a new adapter."""
        df = self._validate_input(X)
        cloned = clone(self._model)
        fit_kwargs: dict[str, Any] = {}
        if sample_weight is not None:
            if isinstance(cloned, Pipeline):
                last_name, last_est = cloned.steps[-1]
                if "sample_weight" in inspect.signature(last_est.fit).parameters:
                    fit_kwargs[f"{last_name}__sample_weight"] = sample_weight
            elif "sample_weight" in inspect.signature(cloned.fit).parameters:
                fit_kwargs["sample_weight"] = sample_weight
        cloned.fit(df, y, **fit_kwargs)
        return SklearnAdapter(cloned, self.metadata)

    def save(self, path: Path) -> None:
        joblib.dump(self._model, path)


class _UnfittedSklearnAdapter(SklearnAdapter):
    """Unfitted clone produced by `SklearnAdapter.clone_unfitted()`."""

    def __init__(self, model: BaseEstimator, metadata: ModelMetadata, n_features: int) -> None:
        ModelAdapter.__init__(self, metadata)
        self._model = model
        self._classes = np.array([])
        self._n_features = n_features

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        raise AdapterCapabilityError("Cannot call predict() on an unfitted clone; call fit() first.")

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        raise AdapterCapabilityError(
            "Cannot call predict_proba() on an unfitted clone; call fit() first."
        )


def build_sklearn_adapter(
    model: BaseEstimator,
    source_path: Path,
    file_hash: str,
) -> SklearnAdapter:
    """Construct a SklearnAdapter with captured library version and feature names."""
    feat_names = (
        [str(c) for c in model.feature_names_in_]
        if hasattr(model, "feature_names_in_")
        else None
    )
    meta = ModelMetadata(
        model_family="sklearn",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        source_path=source_path,
        file_hash=file_hash,
        library_version=sklearn.__version__,
        library_versions={"scikit-learn": sklearn.__version__},
        feature_names=feat_names,
    )
    return SklearnAdapter(model, meta)
