"""Local baseline: one autoencoder per node, trained only on that node's normal data.

This is the "before" of every later comparison (federated model, transfer, D3).
Each (node, seed) pair is one MLflow run; all results are also written to a CSV file.

Usage (all 15 nodes, 3 seeds, about 45 minutes on a laptop CPU):
    python -m hpc_anomaly_ftl.baselines --seeds 0 1 2

Quick check (one node, one epoch):
    python -m hpc_anomaly_ftl.baselines --nodes 9 --seeds 0 --epochs 1

Results: `mlflow ui` (from the project folder) and results/local_baseline.csv.
"""

import argparse
import time
from pathlib import Path

import mlflow
import pandas as pd
import torch

from hpc_anomaly_ftl import task
from hpc_anomaly_ftl.data.partition import default_partition, usable_nodes
from hpc_anomaly_ftl.data.preprocess import NodeData, load_node
from hpc_anomaly_ftl.metrics import detection_metrics
from hpc_anomaly_ftl.model import DenseAutoencoder

EXPERIMENT_NAME = "local-baseline"


def train_and_evaluate(
    node_data: NodeData,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    percentile: float,
) -> tuple[dict[str, float], list[float]]:
    """Train a fresh autoencoder on the node's normal training rows; evaluate on its test rows.

    Returns the test metrics (plus the threshold and training time) and the loss per epoch.
    """
    torch.manual_seed(seed)  # same initial weights for a given seed
    model = DenseAutoencoder(input_dim=node_data.x_train.shape[1])
    x_train = torch.from_numpy(node_data.x_train)
    x_test = torch.from_numpy(node_data.x_test)

    start = time.perf_counter()
    losses = task.train_with_history(
        model, x_train, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed
    )
    train_seconds = time.perf_counter() - start

    # Threshold from the errors on the (normal) training rows; scores on the test rows.
    threshold = task.fit_threshold(task.reconstruction_errors(model, x_train), percentile)
    test_scores = task.reconstruction_errors(model, x_test).numpy()

    metrics = detection_metrics(node_data.y_test, test_scores, threshold)
    metrics["threshold"] = threshold
    metrics["train_seconds"] = train_seconds
    return metrics, losses


def node_role(node: int) -> str:
    federated, targets = default_partition()
    if node in federated:
        return "federated"
    if node in targets:
        return "target"
    return "unused"


def main() -> None:
    parser = argparse.ArgumentParser(description="Local autoencoder baseline per node.")
    parser.add_argument("--nodes", type=int, nargs="+", default=usable_nodes())
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=task.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=task.DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=task.DEFAULT_LR)
    parser.add_argument("--percentile", type=float, default=task.DEFAULT_PERCENTILE)
    parser.add_argument("--rack-dir", type=Path, default=Path("data/raw/rack0"))
    parser.add_argument("--out", type=Path, default=Path("results/local_baseline.csv"))
    args = parser.parse_args()

    mlflow.set_experiment(EXPERIMENT_NAME)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for node in args.nodes:
        node_data = load_node(args.rack_dir / f"{node}.parquet")
        for seed in args.seeds:
            with mlflow.start_run(run_name=f"node{node}-seed{seed}"):
                mlflow.set_tags({"node": node, "role": node_role(node), "method": "local"})
                mlflow.log_params(
                    {
                        "node": node,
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
                    }
                )
                metrics, losses = train_and_evaluate(
                    node_data, seed, args.epochs, args.batch_size, args.lr, args.percentile
                )
                for epoch, loss in enumerate(losses, start=1):
                    mlflow.log_metric("train_loss", loss, step=epoch)
                mlflow.log_metrics(metrics)

            row = {"node": node, "role": node_role(node), "seed": seed}
            row.update(metrics)
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.out, index=False)  # rewritten after every run
            print(
                f"node {node:2d} seed {seed}: F1 {metrics['f1']:.3f}  AUC {metrics['roc_auc']:.3f}"
                f"  ({metrics['train_seconds']:.0f}s)"
            )

    print(f"\nResults: {args.out}   |   MLflow: run `mlflow ui` in the project folder")


if __name__ == "__main__":
    main()
