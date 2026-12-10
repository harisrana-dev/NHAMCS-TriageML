"""Run the hospital-grouped CPU PyTorch MLP experiment."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src import config
from src.data import dataset, target
from src.evaluation import prepare_modelling_inputs
from src.evaluation.torch_mlp import MLPConfig, config_metadata
from src.evaluation.torch_mlp_runner import run_torch_mlp_evaluation


def _save_learning_curves(
    history: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Save one seed/fold plot of inner curves and final refit loss."""
    paths = []
    for (seed, fold_id), fold_history in history.groupby(
        ["seed", "fold"],
        sort=True,
    ):
        figure, axis = plt.subplots(figsize=(10, 6))
        early_history = fold_history[
            fold_history["phase"] == "early_stopping"
        ]
        for inner_fold, inner_history in early_history.groupby(
            "inner_fold",
            sort=True,
        ):
            axis.plot(
                inner_history["epoch"],
                inner_history["train_loss"],
                alpha=0.65,
                label=f"Inner {inner_fold} training",
            )
            axis.plot(
                inner_history["epoch"],
                inner_history["val_loss"],
                linestyle="--",
                alpha=0.8,
                label=f"Inner {inner_fold} validation",
            )

        final_history = fold_history[
            fold_history["phase"] == "final_refit"
        ]
        axis.plot(
            final_history["epoch"],
            final_history["train_loss"],
            color="black",
            linewidth=2,
            label="Outer-training refit",
        )
        axis.set(
            title=f"MLP learning curves — seed {seed}, outer fold {fold_id}",
            xlabel="Epoch",
            ylabel="Cross-entropy loss",
        )
        axis.legend(fontsize="small", ncol=2)
        figure.tight_layout()

        path = output_dir / f"learning_curves_seed_{seed}_fold_{fold_id}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(path)

    return paths


def main() -> None:
    run_started = time.perf_counter()
    run_started_utc = datetime.now(timezone.utc)
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=config.REPO_ROOT,
        text=True,
    ).strip()
    source_code_dirty = bool(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                "src",
                "scripts",
                "requirements.txt",
                "requirements-torch-cpu.txt",
                "requirements-xgboost.txt",
            ],
            cwd=config.REPO_ROOT,
            text=True,
        ).strip()
    )
    output_dir = Path("reports/torch_mlp_full")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = config.resolve_dataset_path()
    dataset_identity = dataset.verify_dataset(dataset_path)
    full = dataset.load_raw_dataset(
        path=dataset_path,
        verify=True,
        expect_shape=True,
    )
    population = target.select_modelling_population(full)
    inputs = prepare_modelling_inputs(population)

    print(f"Dataset rows: {inputs.n_rows}")
    print(f"Hospitals: {inputs.n_hospitals}")
    print(f"PyTorch: {torch.__version__}")
    print("Device: CPU")
    training_seeds = (42, 43, 44)
    print(
        "Running five-fold grouped evaluation with shared splits and "
        f"training seeds {training_seeds}..."
    )

    evaluations = []
    for seed in training_seeds:
        mlp_config = MLPConfig(random_state=seed)
        result = run_torch_mlp_evaluation(
            inputs,
            n_splits=5,
            inner_splits=3,
            random_state=config.RANDOM_STATE,
            mlp_config=mlp_config,
        )
        evaluations.append((seed, result))
        print(f"Completed training seed {seed}")

    def combine(frame_name: str) -> pd.DataFrame:
        return pd.concat(
            [
                getattr(result, frame_name).assign(seed=seed)
                for seed, result in evaluations
            ],
            ignore_index=True,
        )

    fold_metrics = combine("fold_metrics")
    summary = combine("summary")
    oof_predictions = combine("oof_predictions")
    per_class_metrics = combine("per_class_metrics")
    pooled_oof_metrics = combine("pooled_oof_metrics")
    training_history = combine("training_history")
    early_stopping = combine("early_stopping")
    confusion_matrices = pd.concat(
        [
            result.confusion_matrices[("torch_mlp", "full")]
            .rename_axis("true")
            .reset_index()
            .assign(seed=seed)
            for seed, result in evaluations
        ],
        ignore_index=True,
    )
    seed_summary = pd.DataFrame(
        [
            {
                "metric": metric,
                "mean_across_seeds": summary[f"{metric}_mean"].mean(),
                "sample_sd_across_seeds": summary[
                    f"{metric}_mean"
                ].std(ddof=1),
            }
            for metric in (
                "macro_f1",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
            )
        ]
    )

    outputs = {
        "fold_metrics.csv": fold_metrics,
        "summary.csv": summary,
        "seed_summary.csv": seed_summary,
        "oof_predictions.csv": oof_predictions,
        "per_class_metrics.csv": per_class_metrics,
        "pooled_oof_metrics.csv": pooled_oof_metrics,
        "training_history.csv": training_history,
        "early_stopping.csv": early_stopping,
        "diagnostics.csv": evaluations[0][1].diagnostics,
        "confusion_matrix.csv": confusion_matrices,
    }

    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False)
        print(f"Saved {filename}: {len(frame)} rows")

    learning_curve_paths = _save_learning_curves(
        training_history,
        output_dir,
    )
    for path in learning_curve_paths:
        print(f"Saved {path.name}")

    metadata = {
        "model": "torch_mlp",
        "condition": "full",
        "device": "cpu",
        "run_started_utc": run_started_utc.isoformat(),
        "source_commit": source_commit,
        "source_code_dirty": source_code_dirty,
        "dataset": {
            "filename": dataset_identity["filename"],
            "size_bytes": dataset_identity["size_bytes"],
            "sha256": dataset_identity["sha256"],
            "verified": dataset_identity["verified"],
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "cpu_count": os.cpu_count(),
        "pytorch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "random_state": config.RANDOM_STATE,
        "outer_split_seed": config.RANDOM_STATE,
        "training_seeds": list(training_seeds),
        "outer_splits": 5,
        "inner_splits": 3,
        "validation_design": (
            "Early stopping is run independently on each of three "
            "hospital-grouped inner folds from each outer training partition. "
            "The median best epoch is selected; outer test hospitals are "
            "never used for early stopping."
        ),
        "refit_design": (
            "Fresh preprocessing and MLP trained on all outer-training rows "
            "for the median best epoch selected from the three inner folds."
        ),
        "early_stopping_artifact": "early_stopping.csv",
        "learning_curve_artifacts": [
            path.name for path in learning_curve_paths
        ],
        "runtime_seconds": {
            "evaluation": sum(
                result.runtime_seconds for _, result in evaluations
            ),
            "end_to_end_before_metadata_write": time.perf_counter() - run_started,
        },
        "seed_design": (
            "The same five outer hospital-grouped folds are used for each "
            "training seed; seeds control model initialization and minibatch "
            "ordering. Per-seed metrics and sample standard deviations across "
            "the three seed-level fold means are reported."
        ),
        "n_rows": inputs.n_rows,
        "n_hospitals": inputs.n_hospitals,
        "mlp_config": config_metadata(MLPConfig(random_state=training_seeds[0])),
        "oof_rows_per_seed": inputs.n_rows,
        "oof_rows_total": len(oof_predictions),
        "evaluation_runs": len(evaluations),
        "seed_summary_artifact": "seed_summary.csv",
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nFold summary by seed:")
    print(summary.to_string(index=False))
    print("\nPooled OOF metrics by seed:")
    print(pooled_oof_metrics.to_string(index=False))
    print("\nAcross-seed summary:")
    print(seed_summary.to_string(index=False))
    print(f"\nAll outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
