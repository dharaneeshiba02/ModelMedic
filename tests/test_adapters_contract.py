"""Comprehensive B8 contract & security tests across all 7 model variants (binary & 3-class)."""

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modelmedic.adapters.base import (
    AdapterCapabilityError,
    AdapterInputError,
    ModelLoadError,
    UnsafeModelFileError,
    UnsupportedModelError,
)
from modelmedic.adapters.loader import load_model_adapter
from modelmedic.types import AdapterLevel


def _make_clf_data(n_classes: int, seed: int = 100) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed + n_classes)
    X = pd.DataFrame(
        {
            "f0": rng.normal(size=90),
            "f1": rng.normal(size=90),
            "f2": rng.normal(size=90),
        }
    )
    y = rng.integers(0, n_classes, size=90)
    return X, y


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize(
    "variant",
    [
        "sklearn_logreg",
        "sklearn_pipeline",
        "xgb_classifier",
        "xgb_booster",
        "lgbm_booster",
        "lgbm_classifier",
        "catboost_classifier",
    ],
)
def test_all_adapters_binary_and_multiclass_contract(
    tmp_path: Path, n_classes: int, variant: str
) -> None:
    X, y = _make_clf_data(n_classes)
    trust_pickle = False

    if variant == "sklearn_logreg":
        model = LogisticRegression(random_state=42, max_iter=200).fit(X, y)
        path = tmp_path / "logreg.pkl"
        joblib.dump(model, path)
        trust_pickle = True
        orig_proba = model.predict_proba(X)
        orig_pred = model.predict(X)
        expected_level = AdapterLevel.REFITTABLE
    elif variant == "sklearn_pipeline":
        model = Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42, max_iter=200))]
        ).fit(X, y)
        path = tmp_path / "pipe.pkl"
        joblib.dump(model, path)
        trust_pickle = True
        orig_proba = model.predict_proba(X)
        orig_pred = model.predict(X)
        expected_level = AdapterLevel.REFITTABLE
    elif variant == "xgb_classifier":
        model = xgb.XGBClassifier(n_estimators=5, max_depth=2, random_state=42, n_jobs=1).fit(X, y)
        path = tmp_path / "xgb.json"
        model.save_model(str(path))
        orig_proba = model.predict_proba(X)
        orig_pred = model.predict(X)
        expected_level = AdapterLevel.REFITTABLE
    elif variant == "xgb_booster":
        dtrain = xgb.DMatrix(X, label=y)
        params = (
            {"objective": "binary:logistic", "max_depth": 2}
            if n_classes == 2
            else {"objective": "multi:softprob", "num_class": n_classes, "max_depth": 2}
        )
        booster = xgb.train(params, dtrain, num_boost_round=5)
        path = tmp_path / "xgb_raw.json"
        booster.save_model(str(path))
        raw = booster.predict(xgb.DMatrix(X))
        orig_proba = np.column_stack([1.0 - raw, raw]) if n_classes == 2 else raw
        orig_pred = np.argmax(orig_proba, axis=1)
        expected_level = AdapterLevel.BLACK_BOX
    elif variant == "lgbm_booster":
        clf = lgb.LGBMClassifier(
            n_estimators=5, max_depth=3, random_state=42, n_jobs=1, verbose=-1
        ).fit(X, y)
        path = tmp_path / "lgbm.txt"
        clf.booster_.save_model(str(path))
        orig_proba = clf.predict_proba(X)
        orig_pred = clf.predict(X)
        expected_level = AdapterLevel.BLACK_BOX
    elif variant == "lgbm_classifier":
        clf = lgb.LGBMClassifier(
            n_estimators=5, max_depth=3, random_state=42, n_jobs=1, verbose=-1
        ).fit(X, y)
        path = tmp_path / "lgbm.pkl"
        joblib.dump(clf, path)
        trust_pickle = True
        orig_proba = clf.predict_proba(X)
        orig_pred = clf.predict(X)
        expected_level = AdapterLevel.REFITTABLE
    else:
        clf = CatBoostClassifier(
            iterations=8, depth=3, random_seed=42, verbose=0, allow_writing_files=False
        ).fit(X, y)
        path = tmp_path / "catboost.cbm"
        clf.save_model(str(path))
        orig_proba = clf.predict_proba(X)
        orig_pred = np.asarray(clf.predict(X)).ravel()
        expected_level = AdapterLevel.REFITTABLE

    adapter = load_model_adapter(path, trust_pickle=trust_pickle)
    assert adapter.capability_level == expected_level
    assert len(adapter.classes_) == n_classes
    assert adapter.n_features == 3
    assert adapter.metadata.file_hash is not None
    assert adapter.metadata.source_path == path

    proba = adapter.predict_proba(X)
    assert proba.shape == (len(X), n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.allclose(proba, orig_proba, atol=1e-5)
    assert np.array_equal(adapter.predict(X), orig_pred)

    # Input validation: wrong column count and wrong column names
    with pytest.raises(AdapterInputError, match="Expected 3 features"):
        adapter.predict_proba(X[["f0", "f1"]])
    with pytest.raises(AdapterInputError, match="Feature name mismatch"):
        adapter.predict_proba(X.rename(columns={"f2": "wrong_col"}))

    # Capability check
    if expected_level == AdapterLevel.REFITTABLE:
        cloned = adapter.clone_unfitted()
        fitted = cloned.fit(X, y, sample_weight=np.ones(len(y)))
        assert fitted.predict_proba(X).shape == (len(X), n_classes)
        # Original adapter remains intact and produces identical predictions
        assert np.allclose(adapter.predict_proba(X), proba)
    else:
        with pytest.raises(AdapterCapabilityError):
            adapter.fit(X, y)


def test_loader_security_logging_and_corrupt_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    X, y = _make_clf_data(2)
    clf = LogisticRegression().fit(X, y)
    pkl_path = tmp_path / "safe.pkl"
    joblib.dump(clf, pkl_path)

    # Without trust_pickle -> UnsafeModelFileError
    with pytest.raises(UnsafeModelFileError):
        load_model_adapter(pkl_path)

    # With trust_pickle=True -> logs SHA-256 and warning
    with caplog.at_level(logging.INFO, logger="modelmedic.adapters.loader"):
        adapter = load_model_adapter(pkl_path, trust_pickle=True)
    assert adapter.metadata.file_hash is not None
    assert adapter.metadata.file_hash in caplog.text
    assert "trust_pickle=True" in caplog.text

    # Unknown extension
    unk = tmp_path / "model.onnx"
    unk.write_bytes(b"dummy")
    with pytest.raises(UnsupportedModelError, match="Unsupported model file extension"):
        load_model_adapter(unk)

    # Truncated/corrupt files across all formats -> ModelLoadError (no raw traceback)
    for name in ("bad.pkl", "bad.json", "bad.txt", "bad.cbm"):
        bad = tmp_path / name
        bad.write_bytes(b"{corrupt_truncated_bytes")
        with pytest.raises(ModelLoadError, match="corrupt or truncated"):
            load_model_adapter(bad, trust_pickle=True)

    # Env var size cap enforced
    monkeypatch.setenv("MAX_MODEL_FILE_MB", "0")
    # 0 is ignored by _resolve_max_model_mb (>0 check), explicit 0 raises
    with pytest.raises(ModelLoadError, match="max_model_file_mb"):
        load_model_adapter(pkl_path, trust_pickle=True, max_model_file_mb=0)
