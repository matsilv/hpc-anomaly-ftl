import torch

from hpc_anomaly_ftl.model import DenseAutoencoder
from hpc_anomaly_ftl.task import (
    feature_error_scale,
    fit_threshold,
    normalized_reconstruction_errors,
    predict,
    reconstruction_errors,
    train,
)


def _structured_data(n: int = 256, dim: int = 20, seed: int = 0) -> torch.Tensor:
    """Synthetic 'normal' data in [0, 1] that lies near a 3-dimensional manifold."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 3, generator=g)
    w = torch.randn(3, dim, generator=g)
    return torch.sigmoid(z @ w)


def _small_model(dim: int = 20) -> DenseAutoencoder:
    torch.manual_seed(0)
    return DenseAutoencoder(input_dim=dim, hidden=(16, 8), latent=4)


def test_training_reduces_reconstruction_error() -> None:
    x = _structured_data()
    model = _small_model()
    before = reconstruction_errors(model, x).mean().item()
    train(model, x, epochs=30, seed=0)
    after = reconstruction_errors(model, x).mean().item()
    assert after < 0.5 * before


def test_training_is_reproducible_with_seed() -> None:
    x = _structured_data()
    losses = []
    for _ in range(2):
        model = _small_model()
        losses.append(train(model, x, epochs=3, seed=42))
    assert losses[0] == losses[1]


def test_frozen_parameters_do_not_change() -> None:
    x = _structured_data()
    model = _small_model()
    model.encoder.requires_grad_(False)
    enc_before = [p.clone() for p in model.encoder.parameters()]
    dec_before = [p.clone() for p in model.decoder.parameters()]
    train(model, x, epochs=2, seed=0)
    enc_after = list(model.encoder.parameters())
    dec_after = list(model.decoder.parameters())
    assert all(torch.equal(a, b) for a, b in zip(enc_before, enc_after, strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(dec_before, dec_after, strict=True))


def test_reconstruction_errors_is_row_wise_mse() -> None:
    x = _structured_data(n=5)
    model = _small_model()
    errors = reconstruction_errors(model, x)
    with torch.no_grad():
        expected = torch.stack([torch.mean((model(row) - row) ** 2) for row in x])
    assert errors.shape == (5,)
    assert torch.allclose(errors, expected)


def test_percentile_threshold_flags_expected_fraction() -> None:
    train_errors = torch.arange(100, dtype=torch.float32)  # 0, 1, ..., 99
    threshold = fit_threshold(train_errors, percentile=98)
    flagged = predict(train_errors, threshold)
    assert flagged.sum().item() == 2  # only 98 and 99 are above the 98th percentile


def test_normalized_errors_weight_features_equally() -> None:
    # A "model" that always outputs zeros: error = x**2 per feature.
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.zero_()
    x_train = torch.tensor([[1.0, 0.1], [1.0, 0.1]])  # feature 0 errs 100x more than feature 1
    scale = feature_error_scale(model, x_train)
    assert torch.allclose(scale, torch.tensor([1.0, 0.01]))
    # A row that is "as wrong as usual" on both features scores 1.
    assert torch.allclose(normalized_reconstruction_errors(model, x_train, scale), torch.ones(2))
    # Doubling the small feature matters as much as doubling the large one.
    a = normalized_reconstruction_errors(model, torch.tensor([[2.0, 0.1]]), scale)
    b = normalized_reconstruction_errors(model, torch.tensor([[1.0, 0.2]]), scale)
    assert torch.allclose(a, b)
