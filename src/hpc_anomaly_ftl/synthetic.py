"""Synthetic 'normal' node data, for tests and the mini-federation.

Every node draws rows from the same distribution (IID): points near a low-dimensional
manifold, squashed into [0, 1] like min-max scaled telemetry. Replaced by real Marconi100
data in the experiments.
"""

import torch
from torch import Tensor

LATENT_DIM = 3


def node_rows(node_id: int, n: int, dim: int, seed: int = 0) -> Tensor:
    """`n` rows of `dim` features in [0, 1] for one node."""
    shared = torch.Generator().manual_seed(seed)
    projection = torch.randn(LATENT_DIM, dim, generator=shared)  # same for every node
    own = torch.Generator().manual_seed(seed + 1 + node_id)
    z = torch.randn(n, LATENT_DIM, generator=own)  # different rows per node
    return torch.sigmoid(z @ projection)


def train_eval_split(x: Tensor, train_fraction: float = 0.8) -> tuple[Tensor, Tensor]:
    """First rows for training, last rows for evaluation (temporal order, no shuffling)."""
    cut = int(len(x) * train_fraction)
    return x[:cut], x[cut:]
