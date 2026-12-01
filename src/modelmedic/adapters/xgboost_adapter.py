"""XGBoost adapter supporting REFITTABLE XGBClassifier and BLACK_BOX raw Booster."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.base import clone

from modelmedic.adapters.base import (
    AdapterCapabilityError,
    ModelAdapter,
    ModelLoadError,
    UnsupportedModelError,
)
from modelmedic.types import AdapterLevel, ModelMetadata, TaskType


def _to_python_int(value: int | np.integer[Any]) -> int:
    """Convert a Python int or numpy integer scalar to a built-in Python int."""
    return value.item() if isinstance(value, np.integer) else value


def _is_regression_objective(objective_name: str) -> bool:
    return objective_name.startswith(("reg:", "count:", "survival:", "rank:"))


def _parse_booster_config(booster: xgb.Booster) -> tuple[str, int]:
    cfg = json.loads(booster.save_config())
    learner = cfg.get("learner", {})
    obj_name = str(learner.get("objective", {}).get("name", ""))
    num_class = int(learner.get("learner_model_param", {}).get("num_class", 0))
    return obj_name, num_class


class XGBoostClassifierAdapter(ModelAdapter):
    """REFITTABLE adapter for scikit-learn API `xgboost.XGBClassifier`."""

    def __init__(self, model: xgb.XGBClassifier, metadata: ModelMetadata) -> None:
        super().__init__(metadata)
        self._model = model
        self._classes = np.asarray(model.classes_)
        n_feat = getattr(model, "n_features_in_", None)
        if n_feat is None:
            n_feat = model.get_booster().num_features()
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
        raw = self._model.predict_proba(df)
        return self._normalize_proba(raw, len(df))

    def clone_unfitted(self) -> XGBoostClassifierAdapter:
        unfitted = clone(self._model)
        return _UnfittedXGBoostAdapter(unfitted, self.metadata, self._n_features)

    def fit(
        self,
        X: pd.DataFrame | pl.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> XGBoostClassifierAdapter:
        df = self._validate_input(X)
        cloned = clone(self._model)
        cloned.fit(df, y, sample_weight=sample_weight)
        return XGBoostClassifierAdapter(cloned, self.metadata)

    def save(self, path: Path) -> None:
        if path.suffix.lower() in {".json", ".ubj"}:
            self._model.save_model(str(path))
        else:
            joblib.dump(self._model, path)


class _UnfittedXGBoostAdapter(XGBoostClassifierAdapter):
    """Unfitted clone produced by `XGBoostClassifierAdapter.clone_unfitted()`."""

    def __init__(self, model: xgb.XGBClassifier, metadata: ModelMetadata, n_features: int) -> None:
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


class XGBoostBoosterAdapter(ModelAdapter):
    """BLACK_BOX adapter wrapping a raw `xgboost.Booster` via `DMatrix`."""

    def __init__(self, booster: xgb.Booster, metadata: ModelMetadata, n_classes: int) -> None:
        super().__init__(metadata)
        self._booster = booster
        self._classes = np.arange(n_classes)
        self._n_features = booster.num_features()

    @property
    def classes_(self) -> np.ndarray:
        return self._classes

    @property
    def n_features(self) -> int:
        return self._n_features

    def predict_proba(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        df = self._validate_input(X)
        dmat = (
            xgb.DMatrix(df, feature_names=self.feature_names)
            if self.feature_names is not None
            else xgb.DMatrix(df.to_numpy())
        )
        raw = self._booster.predict(dmat)
        return self._normalize_proba(raw, len(df))

    def predict(self, X: pd.DataFrame | pl.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def build_xgboost_adapter(
    obj: Any,
    source_path: Path,
    file_hash: str,
) -> ModelAdapter:
    """Wrap an already-loaded XGBoost object (XGBClassifier or raw Booster)."""
    if isinstance(obj, xgb.XGBRegressor):
        raise UnsupportedModelError(
            f"Regressor '{type(obj).__name__}' is not supported: regression is outside M1 scope."
        )

    if isinstance(obj, xgb.XGBClassifier):
        booster_names = obj.get_booster().feature_names
        feat_names: list[str] | None = (
            [str(c) for c in obj.feature_names_in_]
            if hasattr(obj, "feature_names_in_")
            else (list(booster_names) if booster_names is not None else None)
        )
        meta = ModelMetadata(
            model_family="xgboost",
            adapter_level=AdapterLevel.REFITTABLE,
            task_type=TaskType.CLASSIFICATION,
            source_path=source_path,
            file_hash=file_hash,
            library_version=xgb.__version__,
            library_versions={"xgboost": xgb.__version__},
            feature_names=feat_names,
        )
        return XGBoostClassifierAdapter(obj, meta)

    if isinstance(obj, xgb.Booster):
        obj_name, num_class = _parse_booster_config(obj)
        if _is_regression_objective(obj_name):
            raise UnsupportedModelError(
                f"XGBoost Booster objective '{obj_name}' is not supported: "
                "regression is outside M1 scope."
            )
        if obj_name not in {"binary:logistic", "multi:softprob"}:
            raise UnsupportedModelError(
                f"Unsupported XGBoost Booster objective '{obj_name}'. "
                "Expected 'binary:logistic' or 'multi:softprob'."
            )
        n_classes = 2 if obj_name == "binary:logistic" or num_class <= 1 else num_class
        feat_names = list(obj.feature_names) if obj.feature_names else None
        meta = ModelMetadata(
            model_family="xgboost",
            adapter_level=AdapterLevel.BLACK_BOX,
            task_type=TaskType.CLASSIFICATION,
            source_path=source_path,
            file_hash=file_hash,
            library_version=xgb.__version__,
            library_versions={"xgboost": xgb.__version__},
            feature_names=feat_names,
        )
        return XGBoostBoosterAdapter(obj, meta, n_classes=n_classes)

    raise UnsupportedModelError(
        f"Unsupported XGBoost object '{type(obj).__name__}': regression or unknown types are outside M1 scope."
    )


def load_xgboost_native(path: Path, file_hash: str) -> ModelAdapter:
    """Load an XGBoost .json or .ubj model as REFITTABLE XGBClassifier or BLACK_BOX Booster."""
    booster = xgb.Booster()
    try:
        booster.load_model(str(path))
        obj_name, _ = _parse_booster_config(booster)
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load corrupt or truncated XGBoost file '{path}': {exc}"
        ) from exc

    if _is_regression_objective(obj_name):
        raise UnsupportedModelError(
            f"XGBoost model objective '{obj_name}' is not supported: regression is outside M1 scope."
        )

    # Models saved via XGBClassifier.save_model carry scikit_learn metadata attribute
    if booster.attr("scikit_learn") is not None:
        clf = xgb.XGBClassifier()
        try:
            clf.load_model(str(path))
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load XGBClassifier from '{path}': {exc}"
            ) from exc
        return build_xgboost_adapter(clf, source_path=path, file_hash=file_hash)

    return build_xgboost_adapter(booster, source_path=path, file_hash=file_hash)
