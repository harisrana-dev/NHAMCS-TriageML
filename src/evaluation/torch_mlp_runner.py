
"""Hospital-grouped evaluation runner for the CPU PyTorch MLP."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.evaluation.data import (
    LABELS,
    ModellingInputs,
    feature_columns_for,
    select_features,
)
from src.evaluation.metrics import (
    compute_fold_metrics,
    confusion_frame,
    mean_std_summary,
    per_class_frame,
    pooled_metrics_frame,
)
from src.evaluation.nested import make_nested_inner_folds
from src.evaluation.runner import METRIC_COLUMNS, _fold_metric_row
from src.evaluation.splits import GroupedFold, fold_diagnostics, make_grouped_folds
from src.evaluation.torch_mlp import (
    MLPConfig,
    predict_probabilities,
    train_fixed_epochs,
    train_with_early_stopping,
)
from src.preprocessing import features as ft


@dataclass
class TorchMLPEvaluationResult:
    """Evaluation outputs using the repository's standard result schema."""

    fold_metrics: pd.DataFrame
    summary: pd.DataFrame
    oof_predictions: pd.DataFrame
    confusion_matrices: dict[tuple[str, str], pd.DataFrame]
    per_class_metrics: pd.DataFrame
    pooled_oof_metrics: pd.DataFrame
    training_history: pd.DataFrame
    early_stopping: pd.DataFrame
    folds: list[GroupedFold]
    diagnostics: pd.DataFrame
    feature_columns: dict[str, tuple[str, ...]]
    runtime_seconds: float


def run_torch_mlp_evaluation(
    inputs: ModellingInputs,
    *,
    n_splits: int = 5,
    inner_splits: int = 3,
    random_state: int | None = None,
    mlp_config: MLPConfig | None = None,
) -> TorchMLPEvaluationResult:
    """Evaluate the MLP with grouped outer CV and grouped early stopping."""

    if random_state is None:
        random_state = config.RANDOM_STATE

    if mlp_config is None:
        mlp_config = MLPConfig(random_state=random_state)

    run_started = time.perf_counter()
    model_id = "torch_mlp"
    condition = "full"

    columns = feature_columns_for(condition)
    ft.leakage_checks(columns)
    X = select_features(inputs, condition)
    y_all = inputs.y.to_numpy()

    folds = make_grouped_folds(
        inputs.y,
        inputs.groups,
        n_splits=n_splits,
        random_state=random_state,
    )

    oof_pred = np.full(inputs.n_rows, -1, dtype=int)
    oof_fold = np.full(inputs.n_rows, -1, dtype=int)

    fold_rows: list[dict[str, Any]] = []
    per_class_frames: list[pd.DataFrame] = []
    history_frames: list[pd.DataFrame] = []
    early_stopping_rows: list[dict[str, Any]] = []
    confusion: dict[tuple[str, str], pd.DataFrame] = {}

    for fold in folds:
        fold_started = time.perf_counter()
        train_pos = fold.train_positions
        test_pos = fold.test_positions

        # Inner folds are created exclusively from this outer training set.
        inner_folds = make_nested_inner_folds(
            inputs.y.iloc[train_pos],
            inputs.groups.iloc[train_pos],
            train_pos,
            n_splits=inner_splits,
            random_state=random_state,
        )
        best_epochs: list[int] = []
        for inner in inner_folds:
            inner_train_hospitals = set(
                inputs.groups.iloc[inner.train_positions].unique()
            )
            inner_val_hospitals = set(
                inputs.groups.iloc[inner.val_positions].unique()
            )

            if not inner_train_hospitals.issubset(fold.train_hospitals):
                raise RuntimeError(
                    f"Fold {fold.fold_id}: inner-training hospitals are not "
                    "a subset of outer-training hospitals."
                )

            if not inner_val_hospitals.issubset(fold.train_hospitals):
                raise RuntimeError(
                    f"Fold {fold.fold_id}: validation hospitals are not "
                    "a subset of outer-training hospitals."
                )

            if inner_val_hospitals & fold.test_hospitals:
                raise RuntimeError(
                    f"Fold {fold.fold_id}: validation and outer-test "
                    "hospitals overlap."
                )

            if inner_train_hospitals & inner_val_hospitals:
                raise RuntimeError(
                    f"Fold {fold.fold_id}: inner-training and "
                    "inner-validation hospitals overlap."
                )

            # Every early-stopping fit learns preprocessing from its own
            # inner-training hospitals, never its validation or outer-test rows.
            early_preprocessor = ft.preprocessing_only(columns=columns)
            X_inner_train = early_preprocessor.fit_transform(
                X.iloc[inner.train_positions]
            )
            X_inner_val = early_preprocessor.transform(
                X.iloc[inner.val_positions]
            )

            early_result = train_with_early_stopping(
                X_inner_train,
                inputs.y.iloc[inner.train_positions],
                X_inner_val,
                inputs.y.iloc[inner.val_positions],
                config=mlp_config,
            )
            best_epochs.append(early_result.best_epoch)

            early_history = early_result.history.copy()
            early_history["fold"] = fold.fold_id
            early_history["inner_fold"] = inner.fold_id
            early_history["phase"] = "early_stopping"
            history_frames.append(early_history)
            early_stopping_rows.append(
                {
                    "fold": fold.fold_id,
                    "inner_fold": inner.fold_id,
                    "best_epoch": early_result.best_epoch,
                    "stopped_epoch": early_result.stopped_epoch,
                    "best_val_loss": early_result.best_val_loss,
                    "stop_reason": early_result.stop_reason,
                    "n_train": int(inner.train_positions.size),
                    "n_validation": int(inner.val_positions.size),
                    "n_train_hospitals": len(inner_train_hospitals),
                    "n_validation_hospitals": len(inner_val_hospitals),
                }
            )

        # The median is robust to a single noisy validation partition and does
        # not inspect any outer-test outcome.
        selected_epoch = int(np.floor(np.median(best_epochs) + 0.5))

        # Fresh preprocessing fitted on all outer-training rows.
        final_preprocessor = ft.preprocessing_only(columns=columns)
        X_train = final_preprocessor.fit_transform(X.iloc[train_pos])
        X_test = final_preprocessor.transform(X.iloc[test_pos])

        # Refit from scratch using the epoch count selected by inner validation.
        final_result = train_fixed_epochs(
            X_train,
            inputs.y.iloc[train_pos],
            epochs=selected_epoch,
            config=mlp_config,
        )

        final_history = final_result.history.copy()
        final_history["fold"] = fold.fold_id
        final_history["inner_fold"] = None
        final_history["phase"] = "final_refit"
        history_frames.append(final_history)

        probabilities = predict_probabilities(final_result.model, X_test)
        predictions = np.asarray(LABELS)[np.argmax(probabilities, axis=1)]

        y_test = inputs.y.iloc[test_pos].to_numpy()

        metrics = compute_fold_metrics(
            y_test,
            predictions,
            model_id=model_id,
            proba_aligned=probabilities,
        )

        row = _fold_metric_row(
            model=model_id,
            condition=condition,
            fold_id=fold.fold_id,
            metrics=metrics,
        )
        row["n_test"] = int(test_pos.size)
        row["best_epoch"] = selected_epoch
        row["fold_runtime_seconds"] = time.perf_counter() - fold_started
        fold_rows.append(row)

        per_class_frames.append(
            per_class_frame(
                metrics,
                model=model_id,
                condition=condition,
                fold=fold.fold_id,
            )
        )

        oof_pred[test_pos] = predictions
        oof_fold[test_pos] = fold.fold_id

    if np.any(oof_pred < 0):
        missing = int((oof_pred < 0).sum())
        raise RuntimeError(f"Incomplete OOF coverage: {missing} rows missing.")

    oof_predictions = pd.DataFrame(
        {
            "row_index": inputs.X.index.to_numpy(),
            "y_true": y_all,
            "y_pred": oof_pred,
            "fold": oof_fold,
            "model": model_id,
            "condition": condition,
        }
    )

    if oof_predictions["row_index"].duplicated().any():
        raise RuntimeError("Duplicate row_index values in OOF predictions.")

    pooled_oof_metrics = pd.DataFrame(
        [
            pooled_metrics_frame(
                y_all,
                oof_pred,
                model=model_id,
                condition=condition,
            )
        ]
    )

    confusion[(model_id, condition)] = confusion_frame(y_all, oof_pred)

    fold_metrics = pd.DataFrame(fold_rows)

    summary_row: dict[str, Any] = {
        "model": model_id,
        "condition": condition,
        "n_folds": int(len(fold_metrics)),
    }
    for metric in METRIC_COLUMNS:
        stats = mean_std_summary(fold_metrics[metric].tolist())
        summary_row[f"{metric}_mean"] = stats["mean"]
        summary_row[f"{metric}_std"] = stats["std"]
        summary_row[f"{metric}_n_valid"] = stats["n_valid"]

    summary = pd.DataFrame([summary_row])

    per_class_metrics = pd.concat(per_class_frames, ignore_index=True)
    training_history = pd.concat(history_frames, ignore_index=True)

    return TorchMLPEvaluationResult(
        fold_metrics=fold_metrics,
        summary=summary,
        oof_predictions=oof_predictions,
        confusion_matrices=confusion,
        per_class_metrics=per_class_metrics,
        pooled_oof_metrics=pooled_oof_metrics,
        training_history=training_history,
        early_stopping=pd.DataFrame(early_stopping_rows),
        folds=folds,
        diagnostics=fold_diagnostics(folds),
        feature_columns={condition: tuple(columns)},
        runtime_seconds=time.perf_counter() - run_started,
    )
