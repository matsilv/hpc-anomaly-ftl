"""Dense autoencoder for per-node anomaly detection.

Architecture follows the reference implementation of Farooq, Milano and Borghesi
(encoder 100-80-60-40-20, mirrored decoder, ReLU, sigmoid output), re-written in PyTorch.

Each Linear layer (with its activation) is a separate block of `encoder` / `decoder`, so a
single layer can be frozen or re-initialised by index. This is what the selective
unfreezing (fine-tuning only some layers) needs.
"""

from collections.abc import Sequence
from itertools import pairwise

from torch import Tensor, nn

DEFAULT_HIDDEN: tuple[int, ...] = (100, 80, 60, 40)
DEFAULT_LATENT = 20


def _block(in_features: int, out_features: int, activation: nn.Module) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, out_features), activation)


class DenseAutoencoder(nn.Module):
    """Symmetric dense autoencoder.

    Args:
        input_dim: number of input features.
        hidden: sizes of the encoder's hidden layers, from input to latent.
        latent: size of the bottleneck layer.

    Input is expected to be scaled to [0, 1], because the output layer is a sigmoid.
    """

    def __init__(
        self,
        input_dim: int,
        hidden: Sequence[int] = DEFAULT_HIDDEN,
        latent: int = DEFAULT_LATENT,
    ) -> None:
        super().__init__()
        enc_sizes = [input_dim, *hidden, latent]  # e.g. 462 -> 100 -> 80 -> 60 -> 40 -> 20
        dec_sizes = enc_sizes[::-1]  # e.g. 20 -> 40 -> 60 -> 80 -> 100 -> 462

        self.encoder = nn.Sequential(*(_block(i, o, nn.ReLU()) for i, o in pairwise(enc_sizes)))
        # All decoder layers use ReLU except the last one, which uses a sigmoid.
        dec_pairs = list(pairwise(dec_sizes))
        self.decoder = nn.Sequential(
            *(_block(i, o, nn.ReLU()) for i, o in dec_pairs[:-1]),
            _block(*dec_pairs[-1], nn.Sigmoid()),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.decoder(self.encoder(x))
