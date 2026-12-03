"""Which nodes join the federation and which receive the transferred model.

Decisions (see PROGRESS.md):
- rack 0 of the M100 dataset, node 3 excluded (55% of its labelled rows are CRITICAL);
- 10 federated nodes chosen at random with a fixed seed, the other 5 are transfer targets;
- the partition is the same for every experiment seed, so all methods are compared on
  the same target nodes.

Usage:
    python -m hpc_anomaly_ftl.data.partition
"""

import numpy as np

RACK0_NODES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19]
EXCLUDED_NODES = {3: "55% of labelled rows are CRITICAL"}
N_FEDERATED = 10
PARTITION_SEED = 0


def usable_nodes() -> list[int]:
    """Rack 0 nodes minus the excluded ones."""
    nodes = []
    for node in RACK0_NODES:
        if node not in EXCLUDED_NODES:
            nodes.append(node)
    return nodes


def split_nodes(
    nodes: list[int], n_federated: int = N_FEDERATED, seed: int = PARTITION_SEED
) -> tuple[list[int], list[int]]:
    """Random split into (federated, targets), reproducible for a given seed."""
    if not 0 < n_federated < len(nodes):
        raise ValueError(f"n_federated must be between 1 and {len(nodes) - 1}")
    shuffled = np.random.default_rng(seed).permutation(nodes).tolist()
    federated = sorted(shuffled[:n_federated])
    targets = sorted(shuffled[n_federated:])
    return federated, targets


def default_partition() -> tuple[list[int], list[int]]:
    """The partition used in all experiments."""
    return split_nodes(usable_nodes())


if __name__ == "__main__":
    federated, targets = default_partition()
    print(f"Federated ({len(federated)}): {federated}")
    print(f"Targets   ({len(targets)}): {targets}")
    print(f"Excluded: {EXCLUDED_NODES}")
