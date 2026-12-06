
# PyTorch CPU MLP Experiment

## Issue

Issue #16 — Multiclass PyTorch MLP experiment.

## Dataset

The experiment uses the NHAMCS 2022 emergency department dataset.

- Observations: 10,207
- Hospitals: 147
- Target: `IMMEDR`
- Classes: 1, 2, 3, 4, 5

## Model Architecture

A fully connected, multiclass neural network implemented in PyTorch and executed on CPU.

Architecture:

1. Input layer
2. Linear layer with 128 hidden units
3. ReLU activation
4. Dropout (0.30)
5. Linear layer with 64 hidden units
6. ReLU activation
7. Dropout (0.30)
8. Output layer with 5 logits

The model uses `CrossEntropyLoss` for five-class classification. Target labels 1–5 are encoded as 0–4 internally.

## Training Configuration

| Parameter | Value |
|---|---:|
| Hidden dimensions | 128, 64 |
| Dropout | 0.30 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 256 |
| Maximum epochs | 100 |
| Early-stopping patience | 12 |
| Minimum improvement | 0.0001 |
| Random seed | 42 |
| Device | CPU |

Early stopping selects the best epoch using grouped validation loss. The final model is then initialized from scratch and refitted on the complete outer-training partition for the selected number of epochs.

## Evaluation Protocol

The experiment follows the project's hospital-grouped evaluation protocol.

- Five outer grouped folds are used for evaluation.
- Three inner grouped folds are created using only the outer-training partition.
- The first inner split provides the grouped validation partition for early stopping.
- Validation hospitals must belong to the outer-training hospitals.
- Validation hospitals must not overlap with the outer-test hospitals.
- Inner-training and validation hospitals must be disjoint.

Preprocessing is fitted separately within each training partition:

1. During early stopping, the preprocessor is fitted only on inner-training data and then applied to inner-validation data.
2. For final evaluation, a fresh preprocessor is fitted on the complete outer-training partition and applied to the outer-test partition.

The outer-test fold is never used for early stopping or model selection. Explicit hospital-isolation assertions are included in the evaluation runner.

## Reproducibility

The experiment uses random seed 42 and CPU-only PyTorch.

Deterministic algorithms are enabled where feasible. The environment used for the experiment was:

- Python 3.14.2
- NumPy 2.5.5
- pandas 2.3.3
- scikit-learn 1.9.1
- PyTorch 2.15.0+cpu

The experiment uses a single seed. Results therefore do not represent variance across multiple random seeds.

## Results

Five-fold grouped evaluation:

| Metric | Mean | Standard deviation |
|---|---:|---:|
| Macro F1 | 0.307997 | 0.008182 |
| Accuracy | 0.583598 | 0.014146 |
| Balanced accuracy | 0.308443 | 0.006809 |
| ROC AUC | 0.751111 | 0.009680 |

Pooled out-of-fold results:

| Metric | Value |
|---|---:|
| Macro F1 | 0.308952 |
| Accuracy | 0.583619 |
| Balanced accuracy | 0.308521 |
| Number of OOF predictions | 10,207 |

## Class Imbalance Observation

The pooled confusion matrix shows that the model did not correctly predict classes 1 and 5. These minority classes have substantially fewer observations than the middle classes.

The current experiment uses ordinary cross-entropy loss without class weighting. This limitation is documented rather than changing the approved baseline configuration.

## Output Artifacts

Running the experiment creates the following files under `reports/torch_mlp_full/`:

- `fold_metrics.csv` — metrics for each outer fold.
- `summary.csv` — aggregated fold-level metrics.
- `oof_predictions.csv` — all 10,207 out-of-fold predictions.
- `per_class_metrics.csv` — per-class evaluation metrics.
- `pooled_oof_metrics.csv` — metrics calculated over pooled OOF predictions.
- `training_history.csv` — epoch-level training and validation loss, providing CSV learning-curve data.
- `diagnostics.csv` — fold-level evaluation diagnostics.
- `confusion_matrix.csv` — pooled confusion matrix.
- `metadata.json` — experiment configuration and run metadata.

## Running the Experiment

Install the CPU-only PyTorch dependency:

```bash
pip install -r requirements-torch-cpu.txt
```

Set the dataset path and run:

```bash
export NHAMCS_DATA_PATH=/workspaces/nhamcs-data/ed2022-stata.dta
python -m scripts.run_torch_mlp
```

## Tests

Run the model-specific tests:

```bash
pytest -q tests/test_torch_mlp.py
```

Result: 9 passed.

Run the complete test suite:

```bash
pytest -q
```

Result: 95 passed, 2 skipped.

## Scope

This experiment implements and evaluates the PyTorch CPU MLP under the approved grouped evaluation protocol.

Comparison against the Part 3 winning model is reserved for Issue #19.
