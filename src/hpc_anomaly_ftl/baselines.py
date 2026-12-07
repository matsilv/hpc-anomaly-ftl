"""Local baseline: one detector per node, trained only on that node's normal data.

This is the "before" of every later comparison (federated model, transfer, selective
unfreezing).
Detector variants (chosen on validation rows, see model_selection.py):
- AE-2 (default): autoencoder with latent 8, per-feature normalised reconstruction error;
- z-distance (default, reference): model-free distance from the normal training mean;
- AE-0, AE-1: the other autoencoder variants, for completeness.
Each (variant, node, seed) is one MLflow run; all results are also written to a CSV file.
z-distance has no randomness, so it runs once per node (recorded with seed 0).

Usage (AE-2 with 3 seeds + z-distance, 15 nodes, about 35-45 minutes on a laptop CPU):
    python -m hpc_anomaly_ftl.baselines

Quick check (one node, one epoch):
    python -m hpc_anomaly_ftl.baselines --nodes 9 --seeds 0 --epochs 1

Paper-like setup (only to explain the gap with the paper; random split, outages kept):
    python -m hpc_anomaly_ftl.baselines --setup paper-like --variants AE-0 \
        --out results/local_baseline_paperlike.csv

Results: `mlflow ui` (from the project folder) and results/local_baseline.csv.
"""

import argparse
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from hpc_anomaly_ftl import task
from hpc_anomaly_ftl.data.partition import default_partition, usable_nodes
from hpc_anomaly_ftl.data.preprocess import NodeData, load_node
from hpc_anomaly_ftl.metrics import detection_metrics
from hpc_anomaly_ftl.model import DenseAutoencoder
from hpc_anomaly_ftl.model_selection import z_distance

EXPERIMENT_NAME = "local-baseline"

# Data setups: ours (frozen) and the "paper-like" one used only for comparison.
SETUPS = {
    "ours": {
        "split": "temporal",
        "train_fraction": 0.6,
        "max_episode_hours": 24.0,
        "val_fraction": 0.1,
    },
    "paper-like": {
        "split": "random",
        "train_fraction": 0.8,
        "max_episode_hours": None,
        "val_fraction": 0.0,
    },
}

# Autoencoder variants: (latent size, scoring). "z-distance" has no model.
AE_VARIANTS = {
    "AE-0": (20, "plain"),
    "AE-1": (20, "normalized"),
    "AE-2": (8, "normalized"),
}
ALL_VARIANTS = [*AE_VARIANTS, "z-distance"]


def evaluate_autoencoder(
    node_data: NodeData,
    variant: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    percentile: float,
) -> tuple[dict[str, float], list[float]]:
    """Train a fresh autoencoder on the node's normal training rows; evaluate on its test rows.

    Returns the test metrics (plus the threshold and training time) and the loss per epoch.
    """
    latent, scoring = AE_VARIANTS[variant]
    torch.manual_seed(seed)  # same initial weights for a given seed
    model = DenseAutoencoder(input_dim=node_data.x_train.shape[1], latent=latent)
    x_train = torch.from_numpy(node_data.x_train)

    start = time.perf_counter()
    losses = task.train_with_history(
        model, x_train, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed, verbose=True
    )
    train_seconds = time.perf_counter() - start

    metrics = score_and_evaluate(model, node_data, scoring, percentile)
    metrics["train_seconds"] = train_seconds
    return metrics, losses


def score_and_evaluate(
    model: DenseAutoencoder, node_data: NodeData, scoring: str, percentile: float
) -> dict[str, float]:
    """Test metrics of a trained autoencoder on one node (local, federated or centralised).

    Everything uses this node's own data: the per-feature error scale (normalised scoring)
    and the threshold (`percentile` of the scores of its normal training rows).
    """
    x_train = torch.from_numpy(node_data.x_train)
    x_test = torch.from_numpy(node_data.x_test)
    if scoring == "plain":
        train_scores = task.reconstruction_errors(model, x_train)
        test_scores = task.reconstruction_errors(model, x_test)
    else:
        scale = task.feature_error_scale(model, x_train)
        train_scores = task.normalized_reconstruction_errors(model, x_train, scale)
        test_scores = task.normalized_reconstruction_errors(model, x_test, scale)

    threshold = task.fit_threshold(train_scores, percentile)
    metrics = detection_metrics(node_data.y_test, test_scores.numpy(), threshold)
    metrics["threshold"] = threshold
    return metrics


def evaluate_z_distance(node_data: NodeData, percentile: float) -> dict[str, float]:
    """Model-free reference: z-scored distance from the mean of the normal training rows."""
    train_scores = z_distance(node_data, node_data.x_train)
    test_scores = z_distance(node_data, node_data.x_test)
    threshold = float(np.percentile(train_scores, percentile))
    metrics = detection_metrics(node_data.y_test, test_scores, threshold)
    metrics["threshold"] = threshold
    metrics["train_seconds"] = 0.0
    return metrics


def node_role(node: int) -> str:
    federated, targets = default_partition()
    if node in federated:
        return "federated"
    if node in targets:
        return "target"
    return "unused"


def print_node_header(node: int, node_data: NodeData) -> None:
    n_test = len(node_data.y_test)
    n_anomalies = int(node_data.y_test.sum())
    print(
        f"\n=== node {node} ({node_role(node)}) | train: {len(node_data.x_train)} normal rows"
        f" | test: {n_test} rows, {n_anomalies} anomalies ({100 * n_anomalies / n_test:.2f}%) ==="
    )


def print_run_result(metrics: dict[str, float], run_seconds: float, eta_minutes: float) -> None:
    print(
        f"    threshold {metrics['threshold']:.6f} | precision {metrics['precision']:.3f}"
        f"  recall {metrics['recall']:.3f}  F1 {metrics['f1']:.3f}"
        f" | false alarms {100 * metrics['false_alarm_rate']:.2f}%"
        f" | ROC-AUC {metrics['roc_auc']:.3f}"
        f" | PR-AUC {metrics['pr_auc']:.3f} (random: {metrics['anomaly_share']:.3f})"
    )
    print(
        f"    TP {metrics['tp']:.0f}  FP {metrics['fp']:.0f}  FN {metrics['fn']:.0f}"
        f"  TN {metrics['tn']:.0f} | run {run_seconds:.0f}s | about {eta_minutes:.0f} min left"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Local detector baseline per node.")
    parser.add_argument("--nodes", type=int, nargs="+", default=usable_nodes())
    parser.add_argument(
        "--variants", nargs="+", choices=ALL_VARIANTS, default=["AE-2", "z-distance"]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=task.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=task.DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=task.DEFAULT_LR)
    parser.add_argument("--percentile", type=float, default=task.DEFAULT_PERCENTILE)
    parser.add_argument("--rack-dir", type=Path, default=Path("data/raw/rack0"))
    parser.add_argument("--out", type=Path, default=Path("results/local_baseline.csv"))
    parser.add_argument("--setup", choices=list(SETUPS), default="ours")
    args = parser.parse_args()
    setup = SETUPS[args.setup]

    if args.setup == "ours":
        mlflow.set_experiment(EXPERIMENT_NAME)
    else:
        mlflow.set_experiment(f"{EXPERIMENT_NAME}-{args.setup}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # One run per (variant, node, seed); z-distance only once per node.
    runs_per_node = 0
    for variant in args.variants:
        if variant in AE_VARIANTS:
            runs_per_node += len(args.seeds)
        else:
            runs_per_node += 1
    total_runs = len(args.nodes) * runs_per_node
    done_runs = 0
    rows = []
    start_all = time.perf_counter()

    for node in args.nodes:
        node_data = load_node(
            args.rack_dir / f"{node}.parquet",
            train_fraction=setup["train_fraction"],
            max_episode_hours=setup["max_episode_hours"],
            split=setup["split"],
            val_fraction=setup["val_fraction"],
        )
        print_node_header(node, node_data)
        for variant in args.variants:
            if variant in AE_VARIANTS:
                seeds = args.seeds
            else:
                seeds = [0]
            for seed in seeds:
                print(f"  [{done_runs + 1}/{total_runs}] node {node} {variant} seed {seed}")
                run_start = time.perf_counter()
                with mlflow.start_run(run_name=f"{variant}-node{node}-seed{seed}"):
                    mlflow.set_tags(
                        {
                            "node": node,
                            "role": node_role(node),
                            "method": "local",
                            "variant": variant,
                            "setup": args.setup,
                        }
                    )
                    mlflow.log_params(
                        {
                            "node": node,
                            "variant": variant,
                            "seed": seed,
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "lr": args.lr,
                            "optimizer": "RMSprop",
                            "percentile": args.percentile,
                            "n_features": node_data.x_train.shape[1],
                            "train_rows": len(node_data.x_train),
                            "test_rows": len(node_data.x_test),
                            "test_anomalies": int(node_data.y_test.sum()),
                            "split": setup["split"],
                            "train_fraction": setup["train_fraction"],
                            "val_fraction": setup["val_fraction"],
                            "max_episode_hours": str(setup["max_episode_hours"]),
                        }
                    )
                    if variant in AE_VARIANTS:
                        metrics, losses = evaluate_autoencoder(
                            node_data,
                            variant,
                            seed,
                            args.epochs,
                            args.batch_size,
                            args.lr,
                            args.percentile,
                        )
                        for epoch, loss in enumerate(losses, start=1):
                            mlflow.log_metric("train_loss", loss, step=epoch)
                    else:
                        metrics = evaluate_z_distance(node_data, args.percentile)
                    mlflow.log_metrics(metrics)

                row = {
                    "node": node,
                    "role": node_role(node),
                    "variant": variant,
                    "seed": seed,
                    "setup": args.setup,
                }
                row.update(metrics)
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.out, index=False)  # rewritten after every run

                done_runs += 1
                seconds_per_run = (time.perf_counter() - start_all) / done_runs
                eta_minutes = seconds_per_run * (total_runs - done_runs) / 60
                print_run_result(metrics, time.perf_counter() - run_start, eta_minutes)

    print(f"\nResults: {args.out}   |   MLflow: run `mlflow ui` in the project folder")


if __name__ == "__main__":
    main()
