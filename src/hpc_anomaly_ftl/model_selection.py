"""Choose the anomaly detector on the VALIDATION set (end of the training period).

Variants declared before any measurement (see PROGRESS.md, 2026-12-03):
- AE-0: current autoencoder (latent 20), plain mean squared reconstruction error;
- AE-1: same trained model, per-feature normalised reconstruction error;
- AE-2: smaller bottleneck (latent 8), per-feature normalised reconstruction error;
- reference: model-free z-distance (distance from the normal training mean, z-scored).

Selection rule: the variant with the highest mean validation ROC-AUC over the nodes that
have anomalies in their validation window. The test rows are never loaded into a metric here.

Usage (all 15 nodes, seed 0, about 30-40 minutes):
    python -m hpc_anomaly_ftl.model_selection

Other racks (all nodes found in the folder; results file named after the rack):
    python -m hpc_anomaly_ftl.model_selection --rack-dir data/raw/rack1
"""

import argparse
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from hpc_anomaly_ftl import task
from hpc_anomaly_ftl.data.partition import usable_nodes
from hpc_anomaly_ftl.data.preprocess import NodeData, load_node, node_files, node_number
from hpc_anomaly_ftl.model import DenseAutoencoder

EXPERIMENT_NAME = "model-selection"


def train_autoencoder(node_data: NodeData, latent: int, seed: int) -> DenseAutoencoder:
    """Train one autoencoder on the node's normal training rows, printing every epoch."""
    print(f"    training autoencoder, latent {latent} ({len(node_data.x_train)} normal rows)")
    start = time.perf_counter()
    torch.manual_seed(seed)
    model = DenseAutoencoder(input_dim=node_data.x_train.shape[1], latent=latent)
    task.train_with_history(model, torch.from_numpy(node_data.x_train), seed=seed, verbose=True)
    print(f"    done in {time.perf_counter() - start:.0f}s")
    return model


def z_distance(node_data: NodeData, x: np.ndarray) -> np.ndarray:
    """Model-free score of the rows in `x` (see diagnostics.py)."""
    mean = node_data.x_train.mean(axis=0)
    std = node_data.x_train.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return (((x - mean) / std) ** 2).mean(axis=1)


def variant_scores(node_data: NodeData, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For every variant: (scores of the normal training rows, scores of the validation rows).

    The training scores are needed to place the threshold (98th percentile).
    """
    x_train = torch.from_numpy(node_data.x_train)
    x_val = torch.from_numpy(node_data.x_val)

    model_20 = train_autoencoder(node_data, latent=20, seed=seed)
    scale_20 = task.feature_error_scale(model_20, x_train)
    model_8 = train_autoencoder(node_data, latent=8, seed=seed)
    scale_8 = task.feature_error_scale(model_8, x_train)

    return {
        "AE-0": (
            task.reconstruction_errors(model_20, x_train).numpy(),
            task.reconstruction_errors(model_20, x_val).numpy(),
        ),
        "AE-1": (
            task.normalized_reconstruction_errors(model_20, x_train, scale_20).numpy(),
            task.normalized_reconstruction_errors(model_20, x_val, scale_20).numpy(),
        ),
        "AE-2": (
            task.normalized_reconstruction_errors(model_8, x_train, scale_8).numpy(),
            task.normalized_reconstruction_errors(model_8, x_val, scale_8).numpy(),
        ),
        "z-distance": (
            z_distance(node_data, node_data.x_train),
            z_distance(node_data, node_data.x_val),
        ),
    }


def validation_scores(node_data: NodeData, seed: int) -> dict[str, np.ndarray]:
    """Anomaly scores of the validation rows for every variant."""
    result = {}
    for variant, (_, val_scores) in variant_scores(node_data, seed).items():
        result[variant] = val_scores
    return result


def default_nodes(rack_dir: Path) -> list[int]:
    """Rack 0: the usable nodes (node 3 excluded). Other racks: every node file found."""
    if rack_dir.name == "rack0":
        return usable_nodes()
    nodes = []
    for path in node_files(rack_dir):
        nodes.append(node_number(path))
    return nodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose the detector on the validation set.")
    parser.add_argument(
        "--nodes",
        type=int,
        nargs="+",
        default=None,
        help="default: rack 0's usable nodes for rack0, otherwise every node file in --rack-dir",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rack-dir", type=Path, default=Path("data/raw/rack0"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rack = args.rack_dir.name  # e.g. "rack0"
    if args.nodes is None:
        args.nodes = default_nodes(args.rack_dir)
    if args.out is None:
        if rack == "rack0":
            args.out = Path("results/model_selection_val.csv")
        else:
            args.out = Path(f"results/model_selection_val_{rack}.csv")
    print(f"{rack}: nodes {args.nodes}")

    mlflow.set_experiment(EXPERIMENT_NAME)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    start_all = time.perf_counter()

    for position, node in enumerate(args.nodes, start=1):
        node_data = load_node(args.rack_dir / f"{node}.parquet")
        n_anomalies = int(node_data.y_val.sum())
        n_val = len(node_data.y_val)
        print(
            f"\n=== [{position}/{len(args.nodes)}] {rack} node {node}: {n_val} validation rows,"
            f" {n_anomalies} anomalies ==="
        )
        if n_anomalies == 0:
            print("    no anomalies in validation: skipped (ROC-AUC undefined)")
            continue

        scores = validation_scores(node_data, args.seed)
        for variant, values in scores.items():
            row = {
                "rack": rack,
                "node": node,
                "variant": variant,
                "seed": args.seed,
                "val_anomalies": n_anomalies,
                "val_roc_auc": roc_auc_score(node_data.y_val, values),
                "val_pr_auc": average_precision_score(node_data.y_val, values),
                "val_anomaly_share": float(node_data.y_val.mean()),
            }
            rows.append(row)
            with mlflow.start_run(run_name=f"{variant}-{rack}-node{node}-seed{args.seed}"):
                mlflow.set_tags({"rack": rack, "node": node, "variant": variant})
                mlflow.log_params({"node": node, "variant": variant, "seed": args.seed})
                mlflow.log_metrics(
                    {"val_roc_auc": row["val_roc_auc"], "val_pr_auc": row["val_pr_auc"]}
                )
            print(
                f"    {variant:10s} ROC-AUC {row['val_roc_auc']:.3f}"
                f"  PR-AUC {row['val_pr_auc']:.3f} (random {row['val_anomaly_share']:.3f})"
            )
        pd.DataFrame(rows).to_csv(args.out, index=False)

        elapsed = time.perf_counter() - start_all
        remaining = elapsed / position * (len(args.nodes) - position)
        print(f"    elapsed {elapsed / 60:.1f} min | about {remaining / 60:.0f} min left")

    table = pd.DataFrame(rows)
    summary = table.groupby("variant")[["val_roc_auc", "val_pr_auc"]].mean()
    summary = summary.sort_values("val_roc_auc", ascending=False)
    print("\nMean over nodes with validation anomalies:")
    print(summary.round(3).to_string())
    print(f"\nResults: {args.out}")


if __name__ == "__main__":
    main()
