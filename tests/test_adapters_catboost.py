"""Tests for CatBoost adapter (.cbm REFITTABLE binary/multiclass and regressor rejection)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier, CatBoostRegressor

from modelmedic.adapters.base import UnsupportedModelError
from modelmedic.adapters.loader import load_model_adapter
from modelmedic.types import AdapterLevel


@pytest.mark.parametrize("n_classes", [2, 3])
def test_catboost_classifier_cbm_binary_and_multiclass(tmp_path: Path, n_classes: int) -> None:
    rng = np.random.default_rng(40 + n_classes)
    X = pd.DataFrame({"f0": rng.normal(size=80), "f1": rng.normal(size=80)})
    y = rng.integers(0, n_classes, size=80)

    clf = CatBoostClassifier(
        iterations=10,
        depth=3,
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    )
    clf.fit(X, y)
    cbm_path = tmp_path / f"cb_{n_classes}.cbm"
    clf.save_model(str(cbm_path))

    adapter = load_model_adapter(cbm_path)
    assert adapter.family == "catboost"
    assert adapter.capability_level == AdapterLevel.REFITTABLE
    assert np.array_equal(adapter.classes_, clf.classes_)
    proba = adapter.predict_proba(X)
    assert proba.shape == (80, n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.allclose(proba, clf.predict_proba(X), atol=1e-6)
    assert np.array_equal(adapter.predict(X), np.asarray(clf.predict(X)).ravel())

    cloned = adapter.clone_unfitted()
    fitted = cloned.fit(X, y, sample_weight=np.ones(len(y)))
    assert fitted.predict_proba(X).shape == (80, n_classes)


def test_catboost_regressor_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(44)
    X = pd.DataFrame({"f0": rng.normal(size=30), "f1": rng.normal(size=30)})
    reg = CatBoostRegressor(iterations=5, verbose=0, allow_writing_files=False).fit(
        X, rng.normal(size=30)
    )
    cbm_path = tmp_path / "cb_reg.cbm"
    reg.save_model(str(cbm_path))

    with pytest.raises(UnsupportedModelError, match="regression is outside M1 scope"):
        load_model_adapter(cbm_path)
