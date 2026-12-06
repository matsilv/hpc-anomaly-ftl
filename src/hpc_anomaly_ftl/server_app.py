"""Flower ServerApp: FedAvg over the participating nodes."""

import torch
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, Result

from hpc_anomaly_ftl import config
from hpc_anomaly_ftl.model import DenseAutoencoder

app = ServerApp()


def run_fedavg(grid: Grid, context: Context) -> Result:
    """Run FedAvg and return the final global weights and the per-round metrics."""
    settings = config.server_settings(context)
    torch.manual_seed(int(settings["seed"]))  # same initial global model for a given seed
    global_model = DenseAutoencoder(
        input_dim=int(settings["input-dim"]), latent=int(settings["latent"])
    )

    # All available nodes train and evaluate in every round (C = 1). Weights are
    # averaged in proportion to each node's "num-examples" (McMahan's n_k / n).
    n_nodes = int(settings["num-nodes"])
    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=1.0,
        min_train_nodes=n_nodes,
        min_evaluate_nodes=n_nodes,
        min_available_nodes=n_nodes,
    )
    # The clients cannot read the run settings themselves (see config.py), so they travel
    # with every training and evaluation message.
    record = config.to_config_record(settings)
    return strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(global_model.state_dict()),
        num_rounds=int(settings["num-server-rounds"]),
        train_config=record,
        evaluate_config=record,
    )


@app.main()
def main(grid: Grid, context: Context) -> None:
    run_fedavg(grid, context)
