"""Run configuration shared by the ServerApp and the ClientApp.

`flwr run` fills `context.run_config` from `[tool.flwr.app.config]` in `pyproject.toml`;
`flwr.simulation.run_simulation` passes an empty one. Every key therefore has a default.
"""

from flwr.app import Context

from hpc_anomaly_ftl import task

DEFAULTS: dict[str, int | float] = {
    "num-server-rounds": 3,
    "local-epochs": 1,
    "batch-size": task.DEFAULT_BATCH_SIZE,
    "learning-rate": task.DEFAULT_LR,
    "input-dim": 20,  # synthetic data only; real data sets this from the dataset
    "rows-per-node": 256,  # synthetic data only
    "seed": 0,
}


def get(context: Context, key: str) -> int | float:
    """Value of `key` from the run config, or its default."""
    return context.run_config.get(key, DEFAULTS[key])
