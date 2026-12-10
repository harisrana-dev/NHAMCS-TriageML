"""Tests for grouped, fold-local MLP evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import torch_mlp_runner as runner
from src.evaluation.data import ModellingInputs
from src.evaluation.nested import make_nested_inner_folds
from src.evaluation.splits import make_grouped_folds
from src.evaluation.torch_mlp import MLPConfig
from src.preprocessing import features as ft
from src.preprocessing import sentinels as sn


def _synthetic_inputs() -> ModellingInputs:
    rng = np.random.default_rng(42)
    n_hospitals = 12
    visits_per_hospital = 10
    n_rows = n_hospitals * visits_per_hospital
    index = pd.Index(np.arange(1000, 1000 + n_rows), name="row_index")
    values = {}
    for column in sn.NUMERIC_FEATURES:
        values[column] = rng.normal(size=n_rows)
    for column in sn.METHOD_FLAG_FEATURES:
        values[column] = rng.integers(0, 2, size=n_rows)
    for column in sn.LOW_CARDINALITY_CATEGORICAL:
        values[column] = rng.choice(["a", "b", "c"], size=n_rows)
    for column in sn.RFV_FEATURES:
        values[column] = rng.choice(["r1", "r2", "r3"], size=n_rows)
    X = pd.DataFrame(values, columns=ft.FEATURES, index=index)
    y = pd.Series(
        np.tile(np.asarray([1, 2, 3, 4, 5] * 2), n_hospitals),
        index=index,
        name="IMMEDR",
    )
    groups = pd.Series(
        np.repeat(np.arange(n_hospitals), visits_per_hospital),
        index=index,
        name="HOSPCODE",
    )
    return ModellingInputs(X=X, y=y, groups=groups)


def test_runner_uses_all_inner_folds_and_fits_preprocessing_fold_locally(
    monkeypatch,
):
    inputs = _synthetic_inputs()
    original_preprocessing_only = runner.ft.preprocessing_only
    fitted_rows: list[tuple[int, ...]] = []
    transformed_rows: list[tuple[int, ...]] = []

    class TrackedPreprocessor:
        def __init__(self, delegate):
            self.delegate = delegate

        def fit_transform(self, frame):
            fitted_rows.append(tuple(frame.index))
            return self.delegate.fit_transform(frame)

        def transform(self, frame):
            transformed_rows.append(tuple(frame.index))
            return self.delegate.transform(frame)

    def tracked_preprocessing_only(columns):
        return TrackedPreprocessor(original_preprocessing_only(columns))

    monkeypatch.setattr(
        runner.ft,
        "preprocessing_only",
        tracked_preprocessing_only,
    )

    expected_outer = make_grouped_folds(
        inputs.y,
        inputs.groups,
        n_splits=5,
        random_state=42,
    )
    expected_fits: list[tuple[int, ...]] = []
    expected_transforms: list[tuple[int, ...]] = []
    for fold in expected_outer:
        inner_folds = make_nested_inner_folds(
            inputs.y.iloc[fold.train_positions],
            inputs.groups.iloc[fold.train_positions],
            fold.train_positions,
            n_splits=3,
            random_state=42,
        )
        for inner in inner_folds:
            expected_fits.append(
                tuple(inputs.X.index[inner.train_positions])
            )
            expected_transforms.append(
                tuple(inputs.X.index[inner.val_positions])
            )
        expected_fits.append(tuple(inputs.X.index[fold.train_positions]))
        expected_transforms.append(tuple(inputs.X.index[fold.test_positions]))

    result = runner.run_torch_mlp_evaluation(
        inputs,
        random_state=42,
        mlp_config=MLPConfig(
            hidden_dim_1=8,
            hidden_dim_2=4,
            dropout=0.0,
            batch_size=32,
            max_epochs=2,
            patience=1,
            random_state=42,
        ),
    )

    assert fitted_rows == expected_fits
    assert transformed_rows == expected_transforms
    assert len(result.early_stopping) == 5 * 3
    assert result.early_stopping.groupby("fold")["inner_fold"].nunique().eq(3).all()
    assert result.diagnostics["hospital_overlap"].eq(0).all()

    for fold in expected_outer:
        fold_rows = result.oof_predictions[
            result.oof_predictions["fold"] == fold.fold_id
        ]
        assert set(fold_rows["row_index"]) == set(
            inputs.X.index[fold.test_positions]
        )
        assert not (
            fold.train_hospitals & fold.test_hospitals
        )

    selected_epochs = result.early_stopping.groupby("fold")["best_epoch"].median()
    actual_epochs = result.fold_metrics.set_index("fold")["best_epoch"]
    pd.testing.assert_series_equal(
        actual_epochs.sort_index(),
        selected_epochs.sort_index().astype(int),
        check_names=False,
    )
    assert result.runtime_seconds > 0
    assert set(result.training_history["phase"]) == {
        "early_stopping",
        "final_refit",
    }
