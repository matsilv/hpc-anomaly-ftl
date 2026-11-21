import torch

from hpc_anomaly_ftl.model import DenseAutoencoder


def test_output_shape_and_range() -> None:
    model = DenseAutoencoder(input_dim=462)
    x = torch.rand(8, 462)
    y = model(x)
    assert y.shape == x.shape
    assert torch.all((y >= 0) & (y <= 1))  # sigmoid output


def test_layer_structure_matches_reference() -> None:
    model = DenseAutoencoder(input_dim=462)
    enc = [block[0].out_features for block in model.encoder]
    dec = [block[0].out_features for block in model.decoder]
    assert enc == [100, 80, 60, 40, 20]
    assert dec == [40, 60, 80, 100, 462]
    assert isinstance(model.decoder[-1][1], torch.nn.Sigmoid)


def test_parameter_count_matches_keras_reference() -> None:
    # Same count as the authors' Keras model: sum of (in * out + out) over the 10 Dense layers.
    model = DenseAutoencoder(input_dim=462)
    assert sum(p.numel() for p in model.parameters()) == 125_442


def test_custom_sizes() -> None:
    model = DenseAutoencoder(input_dim=10, hidden=(8,), latent=4)
    assert len(model.encoder) == 2
    assert len(model.decoder) == 2
    assert model(torch.rand(3, 10)).shape == (3, 10)
