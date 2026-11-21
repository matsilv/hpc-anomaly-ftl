"""Training and semi-supervised anomaly scoring for the autoencoder.

The autoencoder is trained on normal rows only. Its reconstruction error is the anomaly
score, and a row is flagged as anomalous when the score exceeds a threshold taken as a
percentile of the training errors.
"""

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_LR = 1e-3  # The paper uses 1e-6; see PROGRESS.md for why we deviate.
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 32
DEFAULT_PERCENTILE = 98.0


def train(
    model: nn.Module,
    x: Tensor,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    optimizer_cls: type[torch.optim.Optimizer] = torch.optim.RMSprop,
    seed: int | None = None,
) -> float:
    """Train `model` to reconstruct `x` with MSE loss. Returns the mean loss of the last epoch.

    Only parameters with `requires_grad=True` are optimised, so frozen layers stay fixed.
    `seed` makes the minibatch shuffling reproducible.
    """
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True, generator=generator)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optimizer_cls(trainable, lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    epoch_loss = float("nan")
    for _ in range(epochs):
        total, n = 0.0, 0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
            n += len(batch)
        epoch_loss = total / n
    return epoch_loss


@torch.no_grad()
def reconstruction_errors(model: nn.Module, x: Tensor) -> Tensor:
    """Anomaly score per row: mean squared error between the row and its reconstruction."""
    model.eval()
    return ((model(x) - x) ** 2).mean(dim=1)


def fit_threshold(train_errors: Tensor, percentile: float = DEFAULT_PERCENTILE) -> float:
    """Threshold = given percentile of the reconstruction errors on the (normal) training data."""
    return torch.quantile(train_errors, percentile / 100).item()


def predict(errors: Tensor, threshold: float) -> Tensor:
    """Boolean mask: True where the row is flagged as anomalous."""
    return errors > threshold
