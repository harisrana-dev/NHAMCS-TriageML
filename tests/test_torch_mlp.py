
"""Tests for the CPU PyTorch MLP used by Issue #16."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.evaluation.data import LABELS
from src.evaluation import torch_mlp
from src.evaluation.torch_mlp import (
    MLPConfig,
    TorchMLP,
    config_metadata,
    predict_labels,
    predict_probabilities,
    train_fixed_epochs,
    train_with_early_stopping,
)


def _toy_multiclass_data():
    rng = np.random.default_rng(42)
    labels = np.repeat(np.asarray(LABELS, dtype=int), 8)
    features = np.vstack(
        [
            rng.normal(loc=label * 2, scale=0.3, size=(8, 4))
            for label in LABELS
        ]
    ).astype(np.float32)
    return features, labels


def test_mlp_has_five_class_output_and_runs_on_cpu():
    model = TorchMLP(input_dim=4)
    features = torch.randn(10, 4)

    logits = model(features)

    assert logits.shape == (10, len(LABELS))
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())


def test_mlp_config_contains_expected_defaults():
    config = MLPConfig()

    assert config.hidden_dim_1 == 256
    assert config.hidden_dim_2 == 128
    assert config.dropout == 0.30
    assert config.learning_rate == 0.001
    assert config.weight_decay == 0.0001
    assert config.random_state == 42

    metadata = config_metadata(config)
    assert metadata["max_epochs"] == 100
    assert metadata["patience"] == 12


def test_early_stopping_trains_and_returns_valid_probabilities():
    features, labels = _toy_multiclass_data()
    config = MLPConfig(max_epochs=8, patience=3, batch_size=16)

    result = train_with_early_stopping(
        features[:32],
        labels[:32],
        features[32:],
        labels[32:],
        config=config,
    )

    probabilities = predict_probabilities(result.model, features[32:])
    predictions = predict_labels(result.model, features[32:])

    assert 1 <= result.best_epoch <= config.max_epochs
    assert result.best_epoch <= result.stopped_epoch <= config.max_epochs
    assert result.best_val_loss is not None
    assert result.stop_reason in {"patience_exhausted", "max_epochs_reached"}
    assert len(result.history) <= config.max_epochs
    assert {"epoch", "train_loss", "val_loss"}.issubset(result.history.columns)
    assert probabilities.shape == (len(labels[32:]), len(LABELS))
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    assert set(predictions).issubset(set(LABELS))
    assert all(parameter.device.type == "cpu" for parameter in result.model.parameters())


def test_early_stopping_records_patience_exhaustion(monkeypatch):
    features, labels = _toy_multiclass_data()
    monkeypatch.setattr(torch_mlp, "_evaluate_loss", lambda *args: 1.0)
    config = MLPConfig(
        max_epochs=5,
        patience=2,
        min_delta=0.0001,
        batch_size=16,
    )

    result = train_with_early_stopping(
        features[:32],
        labels[:32],
        features[32:],
        labels[32:],
        config=config,
    )

    assert result.best_epoch == 1
    assert result.stopped_epoch == 3
    assert result.best_val_loss == 1.0
    assert result.stop_reason == "patience_exhausted"


def test_fixed_epoch_training_runs_for_requested_epochs():
    features, labels = _toy_multiclass_data()
    config = MLPConfig(max_epochs=4, batch_size=16)

    result = train_fixed_epochs(
        features,
        labels,
        epochs=4,
        config=config,
    )

    assert result.best_epoch == 4
    assert result.stopped_epoch == 4
    assert result.best_val_loss is None
    assert result.stop_reason == "fixed_epochs"
    assert len(result.history) == 4
    assert result.history["val_loss"].isna().all()
    assert all(parameter.device.type == "cpu" for parameter in result.model.parameters())


def test_training_is_reproducible_with_same_seed():
    features, labels = _toy_multiclass_data()
    config = MLPConfig(max_epochs=3, batch_size=16, random_state=42)

    first = train_fixed_epochs(features, labels, epochs=3, config=config)
    second = train_fixed_epochs(features, labels, epochs=3, config=config)

    first_probabilities = predict_probabilities(first.model, features)
    second_probabilities = predict_probabilities(second.model, features)

    np.testing.assert_allclose(
        first_probabilities,
        second_probabilities,
        rtol=0,
        atol=1e-7,
    )


def test_invalid_input_dimension_is_rejected():
    with pytest.raises(ValueError, match="input_dim"):
        TorchMLP(input_dim=0)


def test_unknown_target_labels_are_rejected():
    features = np.ones((5, 3), dtype=np.float32)
    labels = np.asarray([1, 2, 3, 4, 6])

    with pytest.raises(ValueError, match="Unknown target labels"):
        train_fixed_epochs(features, labels, epochs=1)


def test_mismatched_training_rows_are_rejected():
    features = np.ones((5, 3), dtype=np.float32)
    labels = np.asarray([1, 2, 3, 4])

    with pytest.raises(ValueError, match="row counts"):
        train_fixed_epochs(features, labels, epochs=1)


def test_invalid_epoch_count_is_rejected():
    features, labels = _toy_multiclass_data()

    with pytest.raises(ValueError, match="epochs"):
        train_fixed_epochs(features, labels, epochs=0)
