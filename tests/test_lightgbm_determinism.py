"""Fast determinism check for LightGBM configuration used in chooser/grid.py."""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier


def test_lightgbm_predictions_deterministic_with_same_seed() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(600, 10))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=600) > 0).astype(int)

    preds = []
    for _ in range(2):
        est = LGBMClassifier(
            n_estimators=30,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        est.fit(X, y)
        preds.append(est.predict_proba(X))

    assert np.array_equal(preds[0], preds[1]), (
        "Default LGBMClassifier(n_jobs=1) produced non-identical probabilities across fits."
    )


def test_lightgbm_predictions_deterministic_flag_mode() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(600, 10))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=600) > 0).astype(int)

    preds = []
    for _ in range(2):
        est = LGBMClassifier(
            n_estimators=30,
            random_state=42,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        est.fit(X, y)
        preds.append(est.predict_proba(X))

    assert np.array_equal(preds[0], preds[1])
