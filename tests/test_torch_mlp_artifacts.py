"""Tests for MLP learning-curve artifact generation."""

from __future__ import annotations

import pandas as pd

from scripts.run_torch_mlp import _save_learning_curves


def test_learning_curve_artifacts_include_inner_validation_and_refit(tmp_path):
    history = pd.DataFrame(
        [
            {
                "fold": 0,
                "seed": 42,
                "inner_fold": 0,
                "phase": "early_stopping",
                "epoch": 1,
                "train_loss": 1.2,
                "val_loss": 1.3,
            },
            {
                "fold": 0,
                "seed": 42,
                "inner_fold": 0,
                "phase": "early_stopping",
                "epoch": 2,
                "train_loss": 1.0,
                "val_loss": 1.1,
            },
            {
                "fold": 0,
                "seed": 42,
                "inner_fold": None,
                "phase": "final_refit",
                "epoch": 1,
                "train_loss": 1.1,
                "val_loss": float("nan"),
            },
        ]
    )

    paths = _save_learning_curves(history, tmp_path)

    assert [path.name for path in paths] == [
        "learning_curves_seed_42_fold_0.png"
    ]
    assert paths[0].is_file()
    assert paths[0].stat().st_size > 0
