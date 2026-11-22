"""Prepare a (federated) global model for a node that did not take part in training.

The caller chooses which layers stay trainable and which are re-initialised; all the other
layers are frozen. Layers are named like `encoder.0` ... `encoder.4`, `decoder.0` ...
`decoder.4` (input side first), matching the blocks of `DenseAutoencoder`.

Typical configurations:
- paper (Farooq et al.): `trainable=decoder_layers(m)`, `reinit=decoder_layers(m)`
- keep the federated decoder and fine-tune it: `trainable=decoder_layers(m)`, `reinit=()`
- selective unfreezing (D3): `trainable=encoder_tail(m, k) + decoder_layers(m)`
- no adaptation: `trainable=()` (use the global model as is)
"""

import copy
from collections.abc import Iterable

from torch import nn

from hpc_anomaly_ftl.model import DenseAutoencoder


def layer_names(model: DenseAutoencoder) -> list[str]:
    """All layer names, from input to output."""
    return [f"encoder.{i}" for i in range(len(model.encoder))] + [
        f"decoder.{i}" for i in range(len(model.decoder))
    ]


def decoder_layers(model: DenseAutoencoder) -> list[str]:
    return [f"decoder.{i}" for i in range(len(model.decoder))]


def encoder_tail(model: DenseAutoencoder, k: int) -> list[str]:
    """The last `k` encoder layers (closest to the latent space)."""
    n = len(model.encoder)
    if not 0 <= k <= n:
        raise ValueError(f"k must be between 0 and {n}, got {k}")
    return [f"encoder.{i}" for i in range(n - k, n)]


def transfer_model(
    global_model: DenseAutoencoder,
    trainable: Iterable[str],
    reinit: Iterable[str] = (),
) -> DenseAutoencoder:
    """Return a copy of `global_model` ready for local fine-tuning on a new node.

    Layers in `trainable` keep `requires_grad=True`; all others are frozen. Layers in
    `reinit` get fresh random weights; they must also be trainable. The global model is
    not modified.
    """
    trainable, reinit = list(trainable), list(reinit)
    names = layer_names(global_model)
    unknown = [n for n in trainable + reinit if n not in names]
    if unknown:
        raise ValueError(f"Unknown layers {unknown}; valid names are {names}")
    frozen_reinit = [n for n in reinit if n not in trainable]
    if frozen_reinit:
        raise ValueError(f"Re-initialised layers must be trainable: {frozen_reinit}")

    model = copy.deepcopy(global_model)
    model.requires_grad_(False)
    for name in trainable:
        model.get_submodule(name).requires_grad_(True)
    for name in reinit:
        linear: nn.Linear = model.get_submodule(name)[0]
        # PyTorch's default initialisation (Kaiming-uniform weights), the same as a freshly
        # built layer. The authors' code draws weights *and* biases from N(0, 1) instead:
        # with std 1 over 5 layers the activations blow up and the sigmoid output saturates,
        # (measured on random input: 99.5% of outputs below 0.01 or above 0.99, vs 0% with
        # the default), so we treat it as a shortcut of their demo, not the paper's method.
        linear.reset_parameters()
    return model
