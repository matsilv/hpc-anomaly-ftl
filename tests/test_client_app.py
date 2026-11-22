"""Unit tests for the node logic of the ClientApp, called in this process (no Ray).

They test `local_train` / `local_evaluate` directly. In a simulation the ClientApp runs
inside Ray worker processes, where IDE breakpoints are not hit; here they are.
"""

import torch
from flwr.app import ArrayRecord, Context, RecordDict

from hpc_anomaly_ftl.client_app import local_evaluate, local_train
from hpc_anomaly_ftl.model import DenseAutoencoder

ROWS = 256  # config default "rows-per-node"; 80/20 split -> 204 train, 52 eval rows


def _context(node_id: int = 0) -> Context:
    return Context(
        run_id=1,
        node_id=node_id,
        node_config={"partition-id": node_id, "num-partitions": 3},
        state=RecordDict(),
        run_config={},  # empty, as in run_simulation: defaults from config.py apply
    )


def _global_arrays() -> tuple[DenseAutoencoder, ArrayRecord]:
    torch.manual_seed(0)
    model = DenseAutoencoder(input_dim=20)
    return model, ArrayRecord(model.state_dict())


def test_local_train_returns_updated_weights_and_example_count() -> None:
    global_model, arrays = _global_arrays()
    new_arrays, metrics = local_train(arrays, lr=1e-3, server_round=1, context=_context())

    new_state = new_arrays.to_torch_state_dict()
    old_state = global_model.state_dict()
    assert new_state.keys() == old_state.keys()
    assert any(not torch.equal(new_state[k], old_state[k]) for k in old_state)
    assert metrics["num-examples"] == int(ROWS * 0.8)


def test_local_train_does_not_modify_received_weights() -> None:
    global_model, arrays = _global_arrays()
    local_train(arrays, lr=1e-3, server_round=1, context=_context())
    received = arrays.to_torch_state_dict()
    assert all(torch.equal(received[k], v) for k, v in global_model.state_dict().items())


def test_local_evaluate_returns_error_on_held_out_rows() -> None:
    _, arrays = _global_arrays()
    metrics = local_evaluate(arrays, _context())
    assert metrics["eval_loss"] > 0
    assert metrics["num-examples"] == ROWS - int(ROWS * 0.8)
