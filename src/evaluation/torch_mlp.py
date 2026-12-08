"""PyTorch CPU MLP model and training utilities for Issue #16."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.data import LABELS


@dataclass(frozen=True)
class MLPConfig:
    """Reproducible MLP training configuration."""

    hidden_dim_1: int = 256
    hidden_dim_2: int = 128
    dropout: float = 0.30
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 12
    min_delta: float = 0.0001
    random_state: int = 42


@dataclass
class TrainingResult:
    """Trained model and its recorded training history."""

    model: nn.Module
    history: pd.DataFrame
    best_epoch: int
    stopped_epoch: int
    best_val_loss: float | None
    stop_reason: str
    config: MLPConfig


class TorchMLP(nn.Module):
    """Two-hidden-layer, five-class multiclass neural network."""

    def __init__(
        self,
        input_dim: int,
        config: MLPConfig | None = None,
    ):
        super().__init__()
        self.config = config or MLPConfig()

        if input_dim < 1:
            raise ValueError("input_dim must be positive.")

        self.network = nn.Sequential(
            nn.Linear(input_dim, self.config.hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_dim_1, self.config.hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_dim_2, len(LABELS)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return five unnormalized class scores (logits)."""
        return self.network(features)


def _set_seed(seed: int) -> None:
    """Set reproducible random seeds for CPU training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def _encode_labels(y: np.ndarray | pd.Series) -> np.ndarray:
    """Convert original labels 1–5 to neural-network indices 0–4."""
    values = np.asarray(y)

    if values.ndim != 1:
        raise ValueError("Target labels must be one-dimensional.")

    label_to_index = {
        int(label): index for index, label in enumerate(LABELS)
    }

    unknown = sorted(set(values.tolist()) - set(label_to_index))
    if unknown:
        raise ValueError(f"Unknown target labels: {unknown}")

    return np.asarray(
        [label_to_index[int(value)] for value in values],
        dtype=np.int64,
    )


def _prepare_features(X: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Validate and convert dense preprocessed features to float32."""
    values = np.asarray(X, dtype=np.float32)

    if values.ndim != 2:
        raise ValueError("Features must be a two-dimensional matrix.")

    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("Feature matrix cannot be empty.")

    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")

    return values


def _make_training_loader(
    X: np.ndarray,
    y: np.ndarray,
    config: MLPConfig,
) -> DataLoader:
    """Build a shuffled CPU training loader with a seeded generator."""
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y),
    )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.random_state)

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """Train for one epoch and return average cross-entropy loss."""
    model.train()
    total_loss = 0.0
    total_rows = 0

    for features, labels in loader:
        optimizer.zero_grad(set_to_none=True)

        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_rows = int(labels.shape[0])
        total_loss += float(loss.item()) * batch_rows
        total_rows += batch_rows

    return total_loss / total_rows


def _evaluate_loss(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    criterion: nn.Module,
) -> float:
    """Calculate loss without updating model parameters."""
    model.eval()

    with torch.no_grad():
        features = torch.from_numpy(X)
        labels = torch.from_numpy(y)
        logits = model(features)
        loss = criterion(logits, labels)

    return float(loss.item())


def _new_model(
    input_dim: int,
    config: MLPConfig,
) -> tuple[TorchMLP, torch.optim.Optimizer, nn.Module]:
    """Create a fresh CPU model, AdamW optimizer, and loss function."""
    model = TorchMLP(input_dim=input_dim, config=config).cpu()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    criterion = nn.CrossEntropyLoss()
    return model, optimizer, criterion


def train_with_early_stopping(
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_val: np.ndarray | pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    *,
    config: MLPConfig | None = None,
) -> TrainingResult:
    """Train using grouped validation data and restore the best epoch."""
    config = config or MLPConfig()

    if config.max_epochs < 1 or config.patience < 1:
        raise ValueError("max_epochs and patience must be positive.")

    X_train = _prepare_features(X_train)
    X_val = _prepare_features(X_val)
    y_train = _encode_labels(y_train)
    y_val = _encode_labels(y_val)

    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Feature and target row counts do not match.")

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("Training and validation feature dimensions differ.")

    _set_seed(config.random_state)

    model, optimizer, criterion = _new_model(X_train.shape[1], config)
    loader = _make_training_loader(X_train, y_train, config)

    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0
    stop_reason = "max_epochs_reached"
    history: list[dict[str, float | int]] = []

    for epoch in range(1, config.max_epochs + 1):
        train_loss = _train_epoch(model, loader, optimizer, criterion)
        val_loss = _evaluate_loss(model, X_val, y_val, criterion)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        if val_loss < best_loss - config.min_delta:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            stop_reason = "patience_exhausted"
            break

    if best_state is None:
        raise RuntimeError("Early stopping did not produce a best model.")

    model.load_state_dict(best_state)

    return TrainingResult(
        model=model,
        history=pd.DataFrame(history),
        best_epoch=best_epoch,
        stopped_epoch=len(history),
        best_val_loss=best_loss,
        stop_reason=stop_reason,
        config=config,
    )


def train_fixed_epochs(
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    *,
    epochs: int,
    config: MLPConfig | None = None,
) -> TrainingResult:
    """Refit on all outer-training rows for the selected epoch count."""
    config = config or MLPConfig()

    if epochs < 1:
        raise ValueError("epochs must be positive.")

    X_train = _prepare_features(X_train)
    y_train = _encode_labels(y_train)

    if len(X_train) != len(y_train):
        raise ValueError("Feature and target row counts do not match.")

    _set_seed(config.random_state)

    model, optimizer, criterion = _new_model(X_train.shape[1], config)
    loader = _make_training_loader(X_train, y_train, config)

    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(model, loader, optimizer, criterion)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": float("nan"),
            }
        )

    return TrainingResult(
        model=model,
        history=pd.DataFrame(history),
        best_epoch=epochs,
        stopped_epoch=epochs,
        best_val_loss=None,
        stop_reason="fixed_epochs",
        config=config,
    )


def predict_probabilities(
    model: nn.Module,
    X: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    """Return probabilities in the fixed original label order 1–5."""
    X = _prepare_features(X)
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

    return probabilities


def predict_labels(
    model: nn.Module,
    X: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    """Return predictions using the original target labels 1–5."""
    probabilities = predict_probabilities(model, X)
    label_values = np.asarray(LABELS)
    return label_values[np.argmax(probabilities, axis=1)]


def config_metadata(config: MLPConfig) -> dict[str, Any]:
    """Return JSON-serializable model configuration."""
    return asdict(config)
