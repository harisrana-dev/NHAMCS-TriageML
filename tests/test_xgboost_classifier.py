"""Tests for the XGBoost adapter used by Issue #13."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from src.evaluation import LABELS


def _xgboost_modules():
    xgboost = pytest.importorskip("xgboost")
    return import_module("scripts.run_xgboost"), xgboost


def _toy_multiclass_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    labels = np.repeat(np.asarray(LABELS, dtype=int), 6)
    features = np.vstack(
        [
            rng.normal(loc=label * 3, scale=0.25, size=(6, 3))
            for label in LABELS
        ]
    )
    return features, labels


def test_xgboost_adapter_fits_and_returns_original_multiclass_labels() -> None:
    run_xgboost, xgboost = _xgboost_modules()
    features, labels = _toy_multiclass_data()
    estimator = run_xgboost.XGBoostUrgencyClassifier(
        max_depth=2,
        n_estimators=4,
        learning_rate=0.2,
        random_state=42,
    )

    estimator.fit(features, labels)

    predictions = estimator.predict(features)
    probabilities = estimator.predict_proba(features)

    assert isinstance(estimator.model_, xgboost.XGBClassifier)
    np.testing.assert_array_equal(estimator.model_.classes_, np.arange(len(LABELS)))
    np.testing.assert_array_equal(estimator.classes_, np.asarray(LABELS))
    assert set(predictions).issubset(set(LABELS))
    assert probabilities.shape == (len(labels), len(LABELS))
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(
        predictions, estimator.classes_[probabilities.argmax(axis=1)]
    )


def test_xgboost_adapter_encodes_labels_and_forwards_sample_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_xgboost, _ = _xgboost_modules()

    class RecordingXGBClassifier:
        def __init__(self, **parameters):
            self.parameters = parameters

        def fit(self, X, y, sample_weight=None):
            self.fit_labels = np.asarray(y)
            self.sample_weight = np.asarray(sample_weight)
            return self

        def predict(self, X):
            return np.full(len(X), len(LABELS) - 1, dtype=int)

        def predict_proba(self, X):
            probabilities = np.zeros((len(X), len(LABELS)))
            probabilities[:, -1] = 1.0
            return probabilities

    monkeypatch.setattr(
        run_xgboost, "XGBClassifier", RecordingXGBClassifier
    )
    features = np.arange(9, dtype=float).reshape(3, 3)
    labels = np.asarray([1, 3, 5])
    weights = np.asarray([0.5, 1.0, 1.5])
    estimator = run_xgboost.XGBoostUrgencyClassifier()

    estimator.fit(features, labels, sample_weight=weights)

    np.testing.assert_array_equal(estimator.model_.fit_labels, [0, 2, 4])
    np.testing.assert_array_equal(estimator.model_.sample_weight, weights)
    np.testing.assert_array_equal(estimator.predict(features), [5, 5, 5])
    assert estimator.model_.parameters["objective"] == "multi:softprob"
    assert estimator.model_.parameters["num_class"] == len(LABELS)
