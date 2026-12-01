"""Tests for LightGBM adapter (.txt Booster BLACK_BOX and pickled LGBMClassifier REFITTABLE)."""

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from modelmedic.adapters.base import AdapterCapabilityError, UnsupportedModelError
from modelmedic.adapters.loader import load_model_adapter
from modelmedic.types import AdapterLevel


@pytest.mark.parametrize("n_classes", [2, 3])
def test_lightgbm_classifier_pickle_and_txt_booster(tmp_path: Path, n_classes: int) -> None:
    rng = np.random.default_rng(30 + n_classes)
    X = pd.DataFrame({"f0": rng.normal(size=100), "f1": rng.normal(size=100)})
    y = rng.integers(0, n_classes, size=100)

    clf = lgb.LGBMClassifier(n_estimators=5, max_depth=3, random_state=42, n_jobs=1, verbose=-1)
    clf.fit(X, y)

    # Pickled LGBMClassifier -> REFITTABLE
    pkl_path = tmp_path / f"lgbm_{n_classes}.pkl"
    joblib.dump(clf, pkl_path)
    refit_adapter = load_model_adapter(pkl_path, trust_pickle=True)
    assert refit_adapter.family == "lightgbm"
    assert refit_adapter.capability_level == AdapterLevel.REFITTABLE
    proba = refit_adapter.predict_proba(X)
    assert proba.shape == (100, n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.allclose(proba, clf.predict_proba(X), atol=1e-6)
    assert np.array_equal(refit_adapter.predict(X), clf.predict(X))

    cloned = refit_adapter.clone_unfitted()
    fitted = cloned.fit(X, y, sample_weight=np.ones(len(y)))
    assert fitted.predict_proba(X).shape == (100, n_classes)

    # Native .txt Booster -> BLACK_BOX
    txt_path = tmp_path / f"lgbm_{n_classes}.txt"
    clf.booster_.save_model(str(txt_path))
    bb_adapter = load_model_adapter(txt_path)
    assert bb_adapter.family == "lightgbm"
    assert bb_adapter.capability_level == AdapterLevel.BLACK_BOX
    bb_proba = bb_adapter.predict_proba(X)
    assert bb_proba.shape == (100, n_classes)
    assert np.allclose(bb_proba.sum(axis=1), 1.0)
    assert np.allclose(bb_proba, proba, atol=1e-5)

    with pytest.raises(AdapterCapabilityError):
        bb_adapter.fit(X, y)


def test_lightgbm_regressor_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(33)
    X = pd.DataFrame({"f0": rng.normal(size=30), "f1": rng.normal(size=30)})
    reg = lgb.LGBMRegressor(n_estimators=3, n_jobs=1, verbose=-1).fit(X, rng.normal(size=30))
    txt_path = tmp_path / "lgbm_reg.txt"
    reg.booster_.save_model(str(txt_path))

    with pytest.raises(UnsupportedModelError, match="regression is outside M1 scope"):
        load_model_adapter(txt_path)
