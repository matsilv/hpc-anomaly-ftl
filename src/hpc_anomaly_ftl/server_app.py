"""Flower ServerApp: FedAvg over the participating nodes."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, Result

from hpc_anomaly_ftl import config
from hpc_anomaly_ftl.model import DenseAutoencoder

app = ServerApp()


def run_fedavg(grid: Grid, context: Context) -> Result:
    """Run FedAvg and return the final global weights and the per-round metrics."""
    torch.manual_seed(int(config.get(context, "seed")))
    global_model = DenseAutoencoder(input_dim=int(config.get(context, "input-dim")))

    # All available nodes train and evaluate in every round (C = 1). Weights are
    # averaged in proportion to each node's "num-examples" (McMahan's n_k / n).
    strategy = FedAvg(fraction_train=1.0, fraction_evaluate=1.0)
    return strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(global_model.state_dict()),
        num_rounds=int(config.get(context, "num-server-rounds")),
        train_config=ConfigRecord({"lr": float(config.get(context, "learning-rate"))}),
    )


@app.main()
def main(grid: Grid, context: Context) -> None:
    run_fedavg(grid, context)
