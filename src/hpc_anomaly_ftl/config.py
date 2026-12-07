"""Settings of a federated run, shared by the ServerApp and the ClientApp.

How settings reach the apps:
- The ServerApp runs in the process that starts the simulation, so an experiment script
  can put its settings in `OVERRIDES` before calling `run_simulation`.
- `flwr.simulation.run_simulation` passes an EMPTY `context.run_config` to the apps, and
  the ClientApps run in separate (Ray) processes, so they cannot see `OVERRIDES`.
  Therefore the server sends the settings to the clients inside every training and
  evaluation message (a `ConfigRecord`), next to the model weights.
"""

from flwr.app import ConfigRecord, Context

from hpc_anomaly_ftl import task

DEFAULTS: dict[str, int | float | str | list[int]] = {
    "num-server-rounds": 3,
    "num-nodes": 2,  # nodes that must take part in every round
    "local-epochs": 1,
    "batch-size": task.DEFAULT_BATCH_SIZE,
    "lr": task.DEFAULT_LR,
    "seed": 0,
    "latent": 20,
    # Data: "synthetic" (tests) or "m100" (real nodes from `rack-dir`).
    "data": "synthetic",
    "input-dim": 20,  # synthetic data only; M100 nodes have 352 features
    "rows-per-node": 256,  # synthetic data only
    "rack-dir": "data/raw/rack0",
    "cache-dir": "data/processed",  # preprocessed nodes (see preprocess.load_node_cached)
    "nodes": [],  # M100 only: node number of each client, indexed by partition-id
}

# Set by experiment scripts before starting a simulation (read by the ServerApp only).
OVERRIDES: dict[str, int | float | str | list[int]] = {}


def server_settings(context: Context) -> dict:
    """Defaults, then the run config (if any, e.g. with `flwr run`), then OVERRIDES."""
    settings = dict(DEFAULTS)
    settings.update(context.run_config)
    settings.update(OVERRIDES)
    return settings


def to_config_record(settings: dict) -> ConfigRecord:
    """Settings to send to the clients (FedAvg adds "server-round" to it)."""
    return ConfigRecord(dict(settings))
