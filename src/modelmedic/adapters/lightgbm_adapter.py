"""LightGBM adapter supporting REFITTABLE LGBMClassifier and BLACK_BOX Booster."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone

from modelmedic.adapters.base import (
    AdapterCapabilityError,
    ModelAdapter,
    ModelLoadError,
    UnsupportedModelError,
)
from modelmedic.types import AdapterLevel, ModelMetadata, TaskType

_REGRESSION_PREFIXES = (
    "regression",
    "l1",
    "l2",
    "huber",
    "fair",
    "poisson",
    "quantile",
    "mape",
    "gamma",
    "tweedie",
    "lambdarank",
    "rank_xendcg",
)


def _to_python_int(value: int | np.integer[Any]) -> int:
    """Convert a Python int or numpy integer scalar to a built-in Python int."""
    return value.item() if isinstance(value, np.integer) else value


class LightGBMClassifierAdapter(ModelAdapter):
    """REFITTABLE adapter for scikit-learn API `lightgbm.LGBMClassifier`."""

    def __init__(self, model: lgb.LGBMClassifier, metadata: ModelMetadata) -> None:
        super().__init__(metadata)
        self._model = model
        self._classes = np.asarray(model.classes_)
        n_feat = getattr(model, "n_features_in_", None) or model.n_features_
        self._n_features = _to_python_int(n_feat)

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
        raw = np.asarray(self._model.predict_proba(df))
        return self._normalize_proba(raw, len(df))

    def clone_unfitted(self) -> LightGBMClassifierAdapter:
        return _UnfittedLightGBMAdapter(clone(self._model), self.metadata, self._n_features)

    def fit(
        self,
        X: pd.DataFrame | pl.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LightGBMClassifierAdapter:
        df = self._validate_input(X)
        cloned = clone(self._model)
        cloned.fit(df, y, sample_weight=sample_weight)
        return LightGBMClassifierAdapter(cloned, self.metadata)

    def save(self, path: Path) -> None:
        if path.suffix.lower() == ".txt":
            self._model.booster_.save_model(str(path))
        else:
            joblib.dump(self._model, path)


class _UnfittedLightGBMAdapter(LightGBMClassifierAdapter):
    """Unfitted clone produced by `LightGBMClassifierAdapter.clone_unfitted()`."""

    def __init__(self, model: lgb.LGBMClassifier, metadata: ModelMetadata, n_features: int) -> None:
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


class LightGBMBoosterAdapter(ModelAdapter):
    """BLACK_BOX adapter wrapping a LightGBM `Booster` loaded from `.txt`."""

    def __init__(self, booster: lgb.Booster, metadata: ModelMetadata, n_classes: int) -> None:
        super().__init__(metadata)
        self._booster = booster
        self._classes = np.arange(n_classes)
        self._n_features = booster.num_feature()

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return self._n_features

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        raw = np.asarray(self._booster.predict(df))
        return self._normalize_proba(raw, len(df))

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def build_lightgbm_adapter(
    obj: Any,
    source_path: Path,
    file_hash: str,
) -> ModelAdapter:
    """Wrap an already-loaded LightGBM object (LGBMClassifier or raw Booster)."""
    if isinstance(obj, lgb.LGBMRegressor):
        raise UnsupportedModelError(
            f"Regressor '{type(obj).__name__}' is not supported: regression is outside M1 scope."
        )

    if isinstance(obj, lgb.LGBMClassifier):
        feat_names = (
            list(obj.feature_name_)
            if hasattr(obj, "feature_name_") and obj.feature_name_
            else None
        )
        meta = ModelMetadata(
            model_family="lightgbm",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            source_path=source_path,
            file_hash=file_hash,
            library_version=lgb.__version__,
            library_versions={"lightgbm": lgb.__version__},
            feature_names=feat_names,
        )
        return LightGBMClassifierAdapter(obj, meta)

    if isinstance(obj, lgb.Booster):
        dump = obj.dump_model()
        objective = str(dump.get("objective", "")).lower()
        if objective.startswith(_REGRESSION_PREFIXES):
            raise UnsupportedModelError(
                f"LightGBM Booster objective '{objective}' is not supported: "
                "regression is outside M1 scope."
            )
        num_class = int(dump.get("num_class", 1))
        n_classes = 2 if num_class <= 1 else num_class
        raw_names = obj.feature_name()
        feat_names = list(raw_names) if raw_names else None
        meta = ModelMetadata(
            model_family="lightgbm",
            adapter_level=AdapterLevel.BLACK_BOX,
            task_type=TaskType.CLASSIFICATION,
            source_path=source_path,
            file_hash=file_hash,
            library_version=lgb.__version__,
            library_versions={"lightgbm": lgb.__version__},
            feature_names=feat_names,
        )
        return LightGBMBoosterAdapter(obj, meta, n_classes=n_classes)

    raise UnsupportedModelError(
        f"Unsupported LightGBM object '{type(obj).__name__}': regression or unknown types are outside M1 scope."
    )


def load_lightgbm_native(path: Path, file_hash: str) -> ModelAdapter:
    """Load a LightGBM `.txt` model file as a BLACK_BOX Booster adapter."""
    try:
        booster = lgb.Booster(model_file=str(path))
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load corrupt or truncated LightGBM file '{path}': {exc}"
        ) from exc
    return build_lightgbm_adapter(booster, source_path=path, file_hash=file_hash)
