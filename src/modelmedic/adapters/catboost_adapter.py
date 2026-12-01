"""CatBoost classifier adapter (.cbm and pickled CatBoostClassifier -> REFITTABLE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import catboost
import joblib
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, CatBoostRegressor

from modelmedic.adapters.base import (
    AdapterCapabilityError,
    ModelAdapter,
    ModelLoadError,
    UnsupportedModelError,
)
from modelmedic.types import AdapterLevel, ModelMetadata, TaskType

_CLASSIFICATION_LOSSES = {
    "logloss",
    "crossentropy",
    "multiclass",
    "multiclassova",
    "multiclassonevsall",
}


class CatBoostClassifierAdapter(ModelAdapter):
    """REFITTABLE adapter for `catboost.CatBoostClassifier`."""

    def __init__(self, model: CatBoostClassifier, metadata: ModelMetadata) -> None:
        super().__init__(metadata)
        self._model = model
        self._classes = np.asarray(model.classes_)
        feat_names = list(model.feature_names_) if getattr(model, "feature_names_", None) else []
        if feat_names:
            self._n_features = len(feat_names)
        else:
            self._n_features = len(model.get_feature_importance())

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return self._n_features

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        return np.asarray(self._model.predict(df)).ravel()

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        raw = np.asarray(self._model.predict_proba(df))
        return self._normalize_proba(raw, len(df))

    def _new_unfitted_estimator(self) -> CatBoostClassifier:
        params = dict(self._model.get_params())
        params["allow_writing_files"] = False
        params["verbose"] = 0
        return CatBoostClassifier(**params)

    def clone_unfitted(self) -> CatBoostClassifierAdapter:
        return _UnfittedCatBoostAdapter(
            self._new_unfitted_estimator(), self.metadata, self._n_features
        )

    def fit(
        self,
        X: pd.DataFrame | pl.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> CatBoostClassifierAdapter:
        df = self._validate_input(X)
        cloned = self._new_unfitted_estimator()
        cloned.fit(df, y, sample_weight=sample_weight)
        return CatBoostClassifierAdapter(cloned, self.metadata)

    def save(self, path: Path) -> None:
        if path.suffix.lower() == ".cbm":
            self._model.save_model(str(path))
        else:
            joblib.dump(self._model, path)


class _UnfittedCatBoostAdapter(CatBoostClassifierAdapter):
    """Unfitted clone produced by `CatBoostClassifierAdapter.clone_unfitted()`."""

    def __init__(self, model: CatBoostClassifier, metadata: ModelMetadata, n_features: int) -> None:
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


def build_catboost_adapter(
    obj: Any,
    source_path: Path,
    file_hash: str,
) -> CatBoostClassifierAdapter:
    """Wrap an already-loaded CatBoostClassifier, rejecting regressors."""
    if isinstance(obj, CatBoostRegressor):
        raise UnsupportedModelError(
            f"Regressor '{type(obj).__name__}' is not supported: regression is outside M1 scope."
        )
    if not isinstance(obj, CatBoostClassifier):
        raise UnsupportedModelError(
            f"Unsupported CatBoost object '{type(obj).__name__}': "
            "regression or unknown types are outside M1 scope."
        )

    all_params = obj.get_all_params()
    loss_fn = str(all_params.get("loss_function", "")).lower()
    if loss_fn and loss_fn not in _CLASSIFICATION_LOSSES:
        raise UnsupportedModelError(
            f"CatBoost loss_function '{loss_fn}' is not supported: regression is outside M1 scope."
        )

    raw_names = getattr(obj, "feature_names_", None)
    feat_names = [str(c) for c in raw_names] if raw_names else None
    meta = ModelMetadata(
        model_family="catboost",
        adapter_level=AdapterLevel.REFITTABLE,
        task_type=TaskType.CLASSIFICATION,
        source_path=source_path,
        file_hash=file_hash,
        library_version=catboost.__version__,
        library_versions={"catboost": catboost.__version__},
        feature_names=feat_names,
    )
    return CatBoostClassifierAdapter(obj, meta)


def load_catboost_native(path: Path, file_hash: str) -> CatBoostClassifierAdapter:
    """Load a CatBoost `.cbm` model file as a REFITTABLE CatBoostClassifierAdapter."""
    clf = CatBoostClassifier(allow_writing_files=False)
    try:
        clf.load_model(str(path))
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load corrupt or truncated CatBoost file '{path}': {exc}"
        ) from exc
    return build_catboost_adapter(clf, source_path=path, file_hash=file_hash)
