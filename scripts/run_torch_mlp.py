"""Run the hospital-grouped CPU PyTorch MLP experiment."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from src import config
from src.data import dataset, target
from src.evaluation import prepare_modelling_inputs
from src.evaluation.torch_mlp import MLPConfig, config_metadata
from src.evaluation.torch_mlp_runner import run_torch_mlp_evaluation


def main() -> None:
    output_dir = Path("reports/torch_mlp_full")
    output_dir.mkdir(parents=True, exist_ok=True)

    full = dataset.load_raw_dataset(verify=True, expect_shape=True)
    population = target.select_modelling_population(full)
    inputs = prepare_modelling_inputs(population)

    mlp_config = MLPConfig(random_state=config.RANDOM_STATE)

    print(f"Dataset rows: {inputs.n_rows}")
    print(f"Hospitals: {inputs.n_hospitals}")
    print(f"PyTorch: {torch.__version__}")
    print("Device: CPU")
    print("Running five-fold grouped evaluation...")

    result = run_torch_mlp_evaluation(
        inputs,
        n_splits=5,
        inner_splits=3,
        random_state=config.RANDOM_STATE,
        mlp_config=mlp_config,
    )

    outputs = {
        "fold_metrics.csv": result.fold_metrics,
        "summary.csv": result.summary,
        "oof_predictions.csv": result.oof_predictions,
        "per_class_metrics.csv": result.per_class_metrics,
        "pooled_oof_metrics.csv": result.pooled_oof_metrics,
        "training_history.csv": result.training_history,
        "diagnostics.csv": result.diagnostics,
        "confusion_matrix.csv": result.confusion_matrices[
            ("torch_mlp", "full")
        ].rename_axis("true").reset_index(),
    }

    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
        print(f"Saved {filename}: {len(frame)} rows")

    metadata = {
        "model": "torch_mlp",
        "condition": "full",
        "device": "cpu",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "random_state": config.RANDOM_STATE,
        "outer_splits": 5,
        "inner_splits": 3,
        "validation_design": (
            "First of three hospital-grouped inner folds from each outer "
            "training partition; outer test hospitals are never used "
            "for early stopping."
        ),
        "refit_design": (
            "Fresh preprocessing and MLP trained on all outer-training rows "
            "for the best epoch count selected by inner validation."
        ),
        "single_seed_limitation": (
            "Results use one random seed (42); variability across independent "
            "training seeds is not estimated."
        ),
        "n_rows": inputs.n_rows,
        "n_hospitals": inputs.n_hospitals,
        "mlp_config": config_metadata(mlp_config),
        "oof_rows": len(result.oof_predictions),
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nFold summary:")
    print(result.summary.to_string(index=False))
    print("\nPooled OOF metrics:")
    print(result.pooled_oof_metrics.to_string(index=False))
    print(f"\nAll outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
