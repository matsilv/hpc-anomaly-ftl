"""Diagnostics for the local baseline (to understand the data, not results for the README).

1. Model-free scores (all nodes, seconds): how well can anomalies be separated *without*
   any learned model? Thresholded like the autoencoder (98th percentile of the scores on
   the normal training rows), so F1 is directly comparable. Two scores, computed on the
   min-max scaled features:
   - "mean_distance": squared distance of each test row from the mean of the normal
     training rows. It is the reconstruction error of a trivial "autoencoder" that always
     outputs the training mean.
   - "z_distance": the same after dividing each feature by its training standard
     deviation (diagonal Mahalanobis distance), so every sensor weighs the same.
   If even these give ROC-AUC ~0.5, the labels are hard to see in these features.

2. Long training (2 nodes, minutes): train for many epochs and evaluate every few epochs.
   Does ROC-AUC improve as the training loss falls, or only the loss?

Usage:
    python -m hpc_anomaly_ftl.diagnostics distances
    python -m hpc_anomaly_ftl.diagnostics long-training --nodes 9 6 --epochs 50 --every 5
"""

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

from hpc_anomaly_ftl import task
from hpc_anomaly_ftl.data.partition import usable_nodes
from hpc_anomaly_ftl.data.preprocess import NodeData, load_node
from hpc_anomaly_ftl.metrics import detection_metrics
from hpc_anomaly_ftl.model import DenseAutoencoder

EXPERIMENT_NAME = "diagnostics"


def distance_scores(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> dict[str, np.ndarray]:
    """Model-free anomaly scores of the rows in `x`, given the normal training statistics."""
    diff = x - mean
    return {
        "mean_distance": (diff**2).mean(axis=1),
        "z_distance": ((diff / std) ** 2).mean(axis=1),
    }


def model_free_metrics(node_data: NodeData, percentile: float) -> dict[str, float]:
    """Detection metrics of the model-free scores, thresholded like the autoencoder.

    Threshold = `percentile` of the scores on the normal training rows; a test row is
    flagged as anomalous if its score is above the threshold.
    """
    # Statistics of the normal training rows (the "typical normal row" and its spread).
    mean = node_data.x_train.mean(axis=0)
    std = node_data.x_train.std(axis=0)
    std = np.where(std > 0, std, 1.0)  # constant features: avoid division by zero

    train_scores = distance_scores(node_data.x_train, mean, std)
    test_scores = distance_scores(node_data.x_test, mean, std)

    result = {}
    for name in train_scores:
        threshold = float(np.percentile(train_scores[name], percentile))
        m = detection_metrics(node_data.y_test, test_scores[name], threshold)
        for metric in ["roc_auc", "f1", "precision", "recall", "false_alarm_rate"]:
            result[f"{name}_{metric}"] = m[metric]
    return result


def run_distances(nodes: list[int], rack_dir: Path, percentile: float) -> pd.DataFrame:
    rows = []
    for node in nodes:
        node_data = load_node(rack_dir / f"{node}.parquet")
        row = {"node": node, "test_anomalies": int(node_data.y_test.sum())}
        row.update(model_free_metrics(node_data, percentile))
        rows.append(row)
        for name in ["mean_distance", "z_distance"]:
            print(
                f"node {node:2d} {name:13s}: AUC {row[f'{name}_roc_auc']:.3f}"
                f"  F1 {row[f'{name}_f1']:.3f}  precision {row[f'{name}_precision']:.3f}"
                f"  recall {row[f'{name}_recall']:.3f}"
                f"  false alarms {100 * row[f'{name}_false_alarm_rate']:.2f}%"
            )
    return pd.DataFrame(rows).set_index("node")


class EpochEvaluator:
    """Called after each training epoch; every `every` epochs it evaluates on the test rows."""

    def __init__(self, node_data: NodeData, every: int, percentile: float) -> None:
        self.x_train = torch.from_numpy(node_data.x_train)
        self.x_test = torch.from_numpy(node_data.x_test)
        self.y_test = node_data.y_test
        self.every = every
        self.percentile = percentile

    def __call__(self, epoch: int, model: nn.Module) -> None:
        if epoch % self.every != 0:
            return
        train_errors = task.reconstruction_errors(model, self.x_train)
        threshold = task.fit_threshold(train_errors, self.percentile)
        scores = task.reconstruction_errors(model, self.x_test).numpy()
        m = detection_metrics(self.y_test, scores, threshold)
        mlflow.log_metrics(
            {
                "test_auc": m["roc_auc"],
                "test_f1": m["f1"],
                "false_alarm_rate": m["false_alarm_rate"],
            },
            step=epoch,
        )
        print(
            f"    epoch {epoch:3d}: AUC {m['roc_auc']:.3f}  F1 {m['f1']:.3f}"
            f"  false alarms {100 * m['false_alarm_rate']:.2f}%"
        )


def run_long_training(nodes: list[int], epochs: int, every: int, rack_dir: Path, seed: int) -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)
    for node in nodes:
        node_data = load_node(rack_dir / f"{node}.parquet")
        print(f"\n=== node {node}: {epochs} epochs, evaluation every {every} ===")
        with mlflow.start_run(run_name=f"long-training-node{node}-seed{seed}"):
            mlflow.set_tags({"node": node, "diagnostic": "long-training"})
            mlflow.log_params({"node": node, "seed": seed, "epochs": epochs, "lr": task.DEFAULT_LR})
            torch.manual_seed(seed)
            model = DenseAutoencoder(input_dim=node_data.x_train.shape[1])
            evaluator = EpochEvaluator(node_data, every, task.DEFAULT_PERCENTILE)
            losses = task.train_with_history(
                model,
                torch.from_numpy(node_data.x_train),
                epochs=epochs,
                seed=seed,
                epoch_callback=evaluator,
            )
            for epoch, loss in enumerate(losses, start=1):
                mlflow.log_metric("train_loss", loss, step=epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostics for the local baseline.")
    parser.add_argument("which", choices=["distances", "long-training"])
    parser.add_argument("--nodes", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rack-dir", type=Path, default=Path("data/raw/rack0"))
    args = parser.parse_args()

    if args.which == "distances":
        nodes = args.nodes or usable_nodes()
        table = run_distances(nodes, args.rack_dir, task.DEFAULT_PERCENTILE)
        out = Path("results/diagnostics_distances.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out)
        print(f"\nSaved: {out}")
    else:
        nodes = args.nodes or [9, 6]
        run_long_training(nodes, args.epochs, args.every, args.rack_dir, args.seed)


if __name__ == "__main__":
    main()
