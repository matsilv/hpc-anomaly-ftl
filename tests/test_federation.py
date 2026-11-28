"""Integration test: a 3-node FedAvg federation on synthetic data, in Flower's simulation."""

from flwr.app import Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import Result
from flwr.simulation import run_simulation

from hpc_anomaly_ftl.client_app import app as client_app
from hpc_anomaly_ftl.model import DenseAutoencoder
from hpc_anomaly_ftl.server_app import run_fedavg

# The ServerApp's main function returns nothing, so the test's version stores the
# strategy result here, where the test can read it after the simulation.
RESULTS: list[Result] = []
server_app_for_test = ServerApp()


@server_app_for_test.main()
def store_result(grid: Grid, context: Context) -> None:
    RESULTS.append(run_fedavg(grid, context))


def test_mini_federation_runs_and_improves() -> None:
    RESULTS.clear()
    run_simulation(
        server_app=server_app_for_test,
        client_app=client_app,
        num_supernodes=3,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )

    assert len(RESULTS) == 1
    result = RESULTS[0]

    # Federated evaluation: mean reconstruction error of the global model on the
    # nodes' held-out data, one value per round (rounds 1, 2, 3).
    eval_loss = [result.evaluate_metrics_clientapp[r]["eval_loss"] for r in (1, 2, 3)]
    assert eval_loss[-1] < eval_loss[0]

    # The final global weights load into a fresh model.
    model = DenseAutoencoder(input_dim=20)
    model.load_state_dict(result.arrays.to_torch_state_dict())
