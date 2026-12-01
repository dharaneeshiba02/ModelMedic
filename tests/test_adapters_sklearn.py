"""Tests for sklearn adapter and loader security/validation rules."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modelmedic.adapters.base import (
    ModelLoadError,
    UnsafeModelFileError,
    UnsupportedModelError,
)
from modelmedic.adapters.loader import load_model_adapter
from modelmedic.types import AdapterLevel


def test_sklearn_logreg_and_pipeline_load_predict_and_refit(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)})
    y = (X["a"] + 0.5 * X["b"] > 0).astype(int).to_numpy()

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
    pipe.fit(X, y)
    path = tmp_path / "pipe.joblib"
    joblib.dump(pipe, path)

    # Without trust_pickle=True -> UnsafeModelFileError
    with pytest.raises(UnsafeModelFileError, match="arbitrary code"):
        load_model_adapter(path)

    adapter = load_model_adapter(path, trust_pickle=True)
    assert adapter.family == "sklearn"
    assert adapter.capability_level == AdapterLevel.REFITTABLE
    assert np.array_equal(adapter.predict(X), pipe.predict(X))
    proba = adapter.predict_proba(X)
    assert proba.shape == (60, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)

    # Refitting via clone_unfitted does not mutate original
    orig_coef = pipe.named_steps["clf"].coef_.copy()
    cloned = adapter.clone_unfitted()
    fitted = cloned.fit(X, 1 - y, sample_weight=np.ones(len(y)))
    assert np.allclose(pipe.named_steps["clf"].coef_, orig_coef)
    assert not np.allclose(fitted.predict_proba(X), proba)


def test_loader_rejects_url_missing_oversized_and_regressor(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="URL"):
        load_model_adapter("https://example.com/model.pkl")

    with pytest.raises(ModelLoadError, match="does not exist"):
        load_model_adapter(tmp_path / "missing.joblib")

    reg = Ridge().fit(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))
    reg_path = tmp_path / "reg.joblib"
    joblib.dump(reg, reg_path)
    with pytest.raises(UnsupportedModelError, match="regression is outside M1 scope"):
        load_model_adapter(reg_path, trust_pickle=True)

    # Size cap enforced
    clf = LogisticRegression().fit(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0, 1]))
    big_path = tmp_path / "small.joblib"
    joblib.dump(clf, big_path)
    with pytest.raises(ModelLoadError, match="max_model_file_mb"):
        load_model_adapter(big_path, trust_pickle=True, max_model_file_mb=0)
