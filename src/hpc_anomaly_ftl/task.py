"""Training and semi-supervised anomaly scoring for the autoencoder.

The autoencoder is trained on normal rows only. Its reconstruction error is the anomaly
score, and a row is flagged as anomalous when the score exceeds a threshold taken as a
percentile of the training errors.
"""

import time
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_LR = 1e-3  # The reference paper uses 1e-6; 1e-3 is a standard value for RMSprop.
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

    See `train_with_history` for the details and for the loss of every epoch.
    """
    history = train_with_history(model, x, epochs, batch_size, lr, optimizer_cls, seed)
    return history[-1]


def train_with_history(
    model: nn.Module,
    x: Tensor,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    optimizer_cls: type[torch.optim.Optimizer] = torch.optim.RMSprop,
    seed: int | None = None,
    verbose: bool = False,
    epoch_callback: Callable[[int, nn.Module], None] | None = None,
) -> list[float]:
    """Train `model` to reconstruct `x` with MSE loss. Returns the mean loss of each epoch.

    Only parameters with `requires_grad=True` are optimised, so frozen layers stay fixed.
    `seed` makes the minibatch shuffling reproducible. One optimiser is used for all
    epochs, so its internal state (RMSprop's running averages) carries over between them.
    `verbose=True` prints the loss and duration of every epoch.
    `epoch_callback(epoch, model)`, if given, is called after every epoch (e.g. to
    evaluate the model during training); it must not change the model's weights.
    """
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    else:
        generator = None
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True, generator=generator)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optimizer_cls(trainable, lr=lr)
    loss_fn = nn.MSELoss()

    # Switch to training mode (sets `model.training = True`; it does NOT train anything).
    # Only layers like Dropout/BatchNorm behave differently in this mode; ours (Linear,
    # ReLU, Sigmoid) don't, but it keeps the code correct if such layers are added.
    # The counterpart `model.eval()` is called in `reconstruction_errors`.
    model.train()
    history = []
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        total, n = 0.0, 0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
            n += len(batch)
        history.append(total / n)
        if verbose:
            seconds = time.perf_counter() - epoch_start
            print(f"    epoch {epoch:2d}/{epochs}  loss {history[-1]:.6f}  ({seconds:.1f}s)")
        if epoch_callback is not None:
            epoch_callback(epoch, model)
            model.train()  # the callback may have switched to eval mode
    return history


@torch.no_grad()
def reconstruction_errors(model: nn.Module, x: Tensor) -> Tensor:
    """Anomaly score per row: mean squared error between the row and its reconstruction."""
    model.eval()
    return ((model(x) - x) ** 2).mean(dim=1)


@torch.no_grad()
def feature_error_scale(model: nn.Module, x_train: Tensor) -> Tensor:
    """Typical squared reconstruction error of each feature on the (normal) training rows.

    Used by `normalized_reconstruction_errors`. A small floor avoids dividing by ~0 for
    features the model reconstructs almost perfectly.
    """
    model.eval()
    per_feature = ((model(x_train) - x_train) ** 2).mean(dim=0)  # one value per feature
    return torch.clamp(per_feature, min=1e-8)


@torch.no_grad()
def normalized_reconstruction_errors(model: nn.Module, x: Tensor, scale: Tensor) -> Tensor:
    """Anomaly score per row with every feature on the same footing.

    Each feature's squared error is divided by its typical error on normal training rows
    (`scale`, from `feature_error_scale`), then averaged. A value of 1 means "as wrong as
    usual"; large values mean "much worse than usual" on some features. Without this, a
    few sensors with large errors dominate the plain mean squared error.
    """
    model.eval()
    squared = (model(x) - x) ** 2
    return (squared / scale).mean(dim=1)


def fit_threshold(train_errors: Tensor, percentile: float = DEFAULT_PERCENTILE) -> float:
    """Threshold = given percentile of the reconstruction errors on the (normal) training data."""
    return torch.quantile(train_errors, percentile / 100).item()


def predict(errors: Tensor, threshold: float) -> Tensor:
    """Boolean mask: True where the row is flagged as anomalous."""
    return errors > threshold
