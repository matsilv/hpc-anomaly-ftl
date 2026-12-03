import pytest

from hpc_anomaly_ftl.data.partition import default_partition, split_nodes, usable_nodes


def test_default_partition_is_the_frozen_one() -> None:
    # Recorded in PROGRESS.md on 2026-12-03. If this fails (e.g. after a numpy upgrade
    # changes the random generator), all experiments would silently use other nodes.
    federated, targets = default_partition()
    assert federated == [2, 5, 6, 7, 8, 10, 14, 16, 17, 19]
    assert targets == [4, 9, 11, 13, 18]


def test_split_is_disjoint_and_complete() -> None:
    nodes = usable_nodes()
    federated, targets = split_nodes(nodes, n_federated=10, seed=1)
    assert 3 not in nodes
    assert len(federated) == 10 and len(targets) == 5
    assert set(federated).isdisjoint(targets)
    assert set(federated) | set(targets) == set(nodes)


def test_invalid_size_raises() -> None:
    with pytest.raises(ValueError):
        split_nodes([1, 2, 3], n_federated=3)
