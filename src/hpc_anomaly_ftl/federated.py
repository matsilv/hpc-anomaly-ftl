"""FedAvg on the 10 federated nodes of rack 0, plus a centralised reference.

Modes:
- federated: FedAvg in Flower's simulation, R rounds x E local epochs (default 10 x 1,
  i.e. the same 10 epochs of computation per node as the local baseline);
- centralized: one AE trained on the POOLED normal training rows of the same nodes (what
  we would get if privacy did not matter), 10 epochs.
The final model is evaluated on each node's TEST rows with that node's own threshold
(98th percentile of the model's scores on its normal training rows), exactly like the
local baseline.

Usage:
    python -m hpc_anomaly_ftl.federated --mode federated
    python -m hpc_anomaly_ftl.federated --mode centralized
Resume after an interruption by giving only the missing seeds (e.g. `--seeds 1 2`): rows
of other seeds already in the results file are kept.

Memory: each seed runs in its own Python process (Ray does not always release its worker
processes on Windows); nodes are preprocessed once into a cache before the simulation; at
most `--max-parallel` clients (default 4) run at the same time.
Results: results/federated.csv (one row per mode, seed and node) and MLflow "federated".
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from flwr.app import Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import Result
from flwr.simulation import run_simulation

from hpc_anomaly_ftl import config, task
from hpc_anomaly_ftl.baselines import score_and_evaluate
from hpc_anomaly_ftl.client_app import app as client_app
from hpc_anomaly_ftl.data.partition import default_partition
from hpc_anomaly_ftl.data.preprocess import DEFAULT_CACHE_DIR, NodeData, load_node_cached
from hpc_anomaly_ftl.model import DenseAutoencoder
from hpc_anomaly_ftl.server_app import run_fedavg

EXPERIMENT_NAME = "federated"
LATENT = 8
SCORING = "normalized"

# The ServerApp's main returns nothing, so this one stores the strategy result here.
RESULTS: list[Result] = []
server_app = ServerApp()


@server_app.main()
def store_result(grid: Grid, context: Context) -> None:
    RESULTS.append(run_fedavg(grid, context))


def node_data(node: int, rack_dir: Path) -> NodeData:
    """One node's preprocessed data, from the cache (built on first use)."""
    return load_node_cached(rack_dir / f"{node}.parquet", cache_dir=DEFAULT_CACHE_DIR)


def train_federated(
    nodes: list[int],
    seed: int,
    rounds: int,
    local_epochs: int,
    rack_dir: Path,
    max_parallel: int,
) -> tuple[DenseAutoencoder, Result]:
    """Run FedAvg in simulation; return the final global model and the per-round metrics."""
    # Fill the cache here, one node at a time, so the clients never run the memory-hungry
    # preprocessing themselves. Every node has the same features after preprocessing, so
    # any node gives the number of inputs.
    for node in nodes:
        input_dim = node_data(node, rack_dir).x_train.shape[1]
    config.OVERRIDES.clear()
    config.OVERRIDES.update(
        {
            "data": "m100",
            # absolute paths: the clients run in other processes
            "rack-dir": str(rack_dir.resolve()),
            "cache-dir": str(DEFAULT_CACHE_DIR.resolve()),
            "nodes": nodes,
            "num-nodes": len(nodes),
            "input-dim": input_dim,
            "latent": LATENT,
            "num-server-rounds": rounds,
            "local-epochs": local_epochs,
            "seed": seed,
        }
    )
    RESULTS.clear()
    # NOTE: `run_simulation` is deprecated in Flower 1.44 ("use `flwr run` instead") and
    # will be removed in a future version. We keep it because it runs the simulation from
    # Python and returns control here, so we can evaluate the final model per node; the
    # Flower version is pinned (< 1.45) in pyproject.toml. Migrating to `flwr run` would
    # need Flower's config file and collecting results through files.
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=len(nodes),
        # Each client needs 1 CPU and Ray gets `max_parallel` CPUs, so at most
        # `max_parallel` clients are in memory at the same time.
        backend_config={
            "client_resources": {"num_cpus": 1, "num_gpus": 0.0},
            "init_args": {"num_cpus": max_parallel},
        },
    )
    result = RESULTS[0]
    model = DenseAutoencoder(input_dim=input_dim, latent=LATENT)
    model.load_state_dict(result.arrays.to_torch_state_dict())
    return model, result


def train_centralized(nodes: list[int], seed: int, epochs: int, rack_dir: Path) -> DenseAutoencoder:
    """Reference: one AE trained on the pooled normal training rows of all nodes."""
    parts = []
    for node in nodes:
        parts.append(node_data(node, rack_dir).x_train)  # each node scaled by itself
    x_pooled = torch.from_numpy(np.concatenate(parts))
    print(f"centralized: {len(x_pooled)} pooled normal training rows from {len(nodes)} nodes")
    torch.manual_seed(seed)
    model = DenseAutoencoder(input_dim=x_pooled.shape[1], latent=LATENT)
    task.train_with_history(model, x_pooled, epochs=epochs, seed=seed, verbose=True)
    return model


def log_rounds(result: Result) -> None:
    """Per-round averages over nodes (weighted by rows) as MLflow curves."""
    for server_round, metrics in result.train_metrics_clientapp.items():
        mlflow.log_metric("train_loss", float(metrics["train_loss"]), step=server_round)
    for server_round, metrics in result.evaluate_metrics_clientapp.items():
        for key in ["eval_loss", "val_roc_auc", "val_pr_auc", "nodes_with_val_anomalies"]:
            if key in metrics:
                mlflow.log_metric(key, float(metrics[key]), step=server_round)


def seed_command(args: argparse.Namespace, seed: int) -> list[str]:
    """Command line that runs this script for a single seed (in a fresh process)."""
    command = [sys.executable, "-m", "hpc_anomaly_ftl.federated", "--mode", args.mode]
    command += ["--seeds", str(seed), "--nodes"] + [str(node) for node in args.nodes]
    command += ["--rounds", str(args.rounds), "--local-epochs", str(args.local_epochs)]
    command += ["--epochs", str(args.epochs), "--max-parallel", str(args.max_parallel)]
    command += ["--rack-dir", str(args.rack_dir), "--out", str(args.out)]
    return command


def save_rows(out: Path, mode: str, seed: int, new_rows: list[dict]) -> None:
    """Write this seed's rows, keeping every other (mode, seed) already in the file."""
    rows = []
    if out.exists():
        previous = pd.read_csv(out)
        same_run = (previous["mode"] == mode) & (previous["seed"] == seed)
        rows = previous[~same_run].to_dict("records")
    rows += new_rows
    pd.DataFrame(rows).sort_values(["mode", "seed", "node"]).to_csv(out, index=False)


def run_seed(args: argparse.Namespace, seed: int) -> None:
    """Train (federated or centralised) with one seed and evaluate on every node's test rows."""
    print(f"\n######## {args.mode}, seed {seed}, nodes {args.nodes} ########")
    mlflow.set_experiment(EXPERIMENT_NAME)
    start = time.perf_counter()
    with mlflow.start_run(run_name=f"{args.mode}-seed{seed}"):
        mlflow.set_tags({"mode": args.mode, "level": "training"})
        mlflow.log_params(
            {
                "mode": args.mode,
                "seed": seed,
                "nodes": str(args.nodes),
                "latent": LATENT,
                "rounds": args.rounds,
                "local_epochs": args.local_epochs,
                "epochs": args.epochs,
                "max_parallel": args.max_parallel,
            }
        )
        if args.mode == "federated":
            model, result = train_federated(
                args.nodes, seed, args.rounds, args.local_epochs, args.rack_dir, args.max_parallel
            )
            log_rounds(result)
        else:
            model = train_centralized(args.nodes, seed, args.epochs, args.rack_dir)
        minutes = (time.perf_counter() - start) / 60
        mlflow.log_metric("train_minutes", minutes)
    print(f"training done in {minutes:.1f} min; evaluating on each node's test rows")

    new_rows = []
    for node in args.nodes:
        metrics = score_and_evaluate(
            model, node_data(node, args.rack_dir), SCORING, task.DEFAULT_PERCENTILE
        )
        with mlflow.start_run(run_name=f"{args.mode}-seed{seed}-node{node}"):
            mlflow.set_tags({"mode": args.mode, "level": "node", "node": node})
            mlflow.log_params({"mode": args.mode, "seed": seed, "node": node})
            mlflow.log_metrics(metrics)
        row = {"mode": args.mode, "seed": seed, "node": node}
        row.update(metrics)
        new_rows.append(row)
        print(
            f"  node {node:2d}: ROC-AUC {metrics['roc_auc']:.3f}"
            f"  PR-AUC {metrics['pr_auc']:.3f}  F1 {metrics['f1']:.3f}"
            f"  false alarms {100 * metrics['false_alarm_rate']:.2f}%"
        )
    save_rows(args.out, args.mode, seed, new_rows)


def main() -> None:
    federated_nodes, _ = default_partition()
    parser = argparse.ArgumentParser(description="FedAvg and centralised reference.")
    parser.add_argument("--mode", choices=["federated", "centralized"], default="federated")
    parser.add_argument("--nodes", type=int, nargs="+", default=federated_nodes)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=task.DEFAULT_EPOCHS, help="centralized")
    parser.add_argument("--max-parallel", type=int, default=4, help="clients at the same time")
    parser.add_argument("--rack-dir", type=Path, default=Path("data/raw/rack0"))
    parser.add_argument("--out", type=Path, default=Path("results/federated.csv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if len(args.seeds) == 1:
        run_seed(args, args.seeds[0])
    else:
        # One fresh process per seed, so every simulation starts with a clean Ray.
        for seed in args.seeds:
            completed = subprocess.run(seed_command(args, seed), check=False)
            if completed.returncode != 0:
                raise SystemExit(f"Seed {seed} failed (exit code {completed.returncode}).")

    print(f"\nResults: {args.out}   |   MLflow experiment: {EXPERIMENT_NAME}")


if __name__ == "__main__":
    main()
