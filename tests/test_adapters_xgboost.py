"""Tests for XGBoost adapter (XGBClassifier .json/.ubj and raw Booster binary/multiclass)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from modelmedic.adapters.base import AdapterCapabilityError, UnsupportedModelError
from modelmedic.adapters.loader import load_model_adapter
from modelmedic.types import AdapterLevel


@pytest.mark.parametrize("ext", [".json", ".ubj"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_xgb_classifier_native_binary_and_multiclass(
    tmp_path: Path, ext: str, n_classes: int
) -> None:
    rng = np.random.default_rng(10 + n_classes)
    X = pd.DataFrame({"f0": rng.normal(size=90), "f1": rng.normal(size=90)})
    y = rng.integers(0, n_classes, size=90)

    clf = xgb.XGBClassifier(n_estimators=5, max_depth=2, random_state=42, n_jobs=1)
    clf.fit(X, y)
    path = tmp_path / f"xgb_clf_{n_classes}{ext}"
    clf.save_model(str(path))

    adapter = load_model_adapter(path)
    assert adapter.family == "xgboost"
    assert adapter.capability_level == AdapterLevel.REFITTABLE
    assert np.array_equal(adapter.classes_, clf.classes_)
    proba = adapter.predict_proba(X)
    assert proba.shape == (90, n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.allclose(proba, clf.predict_proba(X), atol=1e-5)
    assert np.array_equal(adapter.predict(X), clf.predict(X))

    cloned = adapter.clone_unfitted()
    fitted = cloned.fit(X, y, sample_weight=np.ones(len(y)))
    assert fitted.predict_proba(X).shape == (90, n_classes)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_xgb_raw_booster_black_box(tmp_path: Path, n_classes: int) -> None:
    rng = np.random.default_rng(20 + n_classes)
    X = pd.DataFrame({"f0": rng.normal(size=80), "f1": rng.normal(size=80)})
    y = rng.integers(0, n_classes, size=80)
    dtrain = xgb.DMatrix(X, label=y)
    params = (
        {"objective": "binary:logistic", "max_depth": 2}
        if n_classes == 2
        else {"objective": "multi:softprob", "num_class": 3, "max_depth": 2}
    )
    booster = xgb.train(params, dtrain, num_boost_round=5)
    path = tmp_path / f"raw_booster_{n_classes}.json"
    booster.save_model(str(path))

    adapter = load_model_adapter(path)
    assert adapter.family == "xgboost"
    assert adapter.capability_level == AdapterLevel.BLACK_BOX
    proba = adapter.predict_proba(X)
    assert proba.shape == (80, n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0)

    with pytest.raises(AdapterCapabilityError):
        adapter.fit(X, y)


def test_xgb_regressor_rejected(tmp_path: Path) -> None:
    X = pd.DataFrame({"f0": [1.0, 2.0, 3.0, 4.0], "f1": [0.5, 1.0, 1.5, 2.0]})
    reg = xgb.XGBRegressor(n_estimators=3, max_depth=2, n_jobs=1).fit(X, np.array([1.0, 2.0, 3.0, 4.0]))
    path = tmp_path / "xgb_reg.json"
    reg.save_model(str(path))

    with pytest.raises(UnsupportedModelError, match="regression is outside M1 scope"):
        load_model_adapter(path)


def test_xgb_raw_booster_numpy_no_feature_names(tmp_path: Path) -> None:
    from modelmedic.adapters.base import AdapterInputError

    rng = np.random.default_rng(77)
    X_np = rng.normal(size=(60, 3))
    y_np = rng.integers(0, 2, size=60)
    dtrain = xgb.DMatrix(X_np, label=y_np)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2}, dtrain, num_boost_round=4)
    path = tmp_path / "raw_numpy_booster.json"
    booster.save_model(str(path))

    adapter = load_model_adapter(path)
    assert adapter.capability_level == AdapterLevel.BLACK_BOX
    assert adapter.feature_names is None
    assert adapter.n_features == 3

    df_ok = pd.DataFrame(X_np, columns=["c0", "c1", "c2"])
    proba = adapter.predict_proba(df_ok)
    assert proba.shape == (60, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)

    df_bad = pd.DataFrame(X_np[:, :2], columns=["c0", "c1"])
    with pytest.raises(AdapterInputError, match="Expected 3 features"):
        adapter.predict_proba(df_bad)
