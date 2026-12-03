"""Plot ROC and precision-recall curves of the detector variants for one node.

VALIDATION rows only (end of the training period), so the test set stays untouched.
Retrains the two autoencoders of `model_selection.py` for this node (1-2 minutes).

Each curve is drawn by moving the threshold from "flag nothing" to "flag everything".
The marker on each curve is where OUR threshold lands: the 98th percentile of the
scores on the normal training rows.

Usage:
    python -m hpc_anomaly_ftl.plot_curves --node 9
Output: results/plots/curves_node9_val.png (and a table of the numbers in the terminal)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from hpc_anomaly_ftl import task  # noqa: E402
from hpc_anomaly_ftl.data.preprocess import load_node  # noqa: E402
from hpc_anomaly_ftl.model_selection import variant_scores  # noqa: E402

# Fixed order: colour AND line style identify the variant (never colour alone).
STYLES = {
    "AE-0": {"color": "#2a78d6", "linestyle": "-"},
    "AE-1": {"color": "#eb6834", "linestyle": "--"},
    "AE-2": {"color": "#1baf7a", "linestyle": "-."},
    "z-distance": {"color": "#eda100", "linestyle": ":"},
}
SURFACE = "#fcfcfb"
TEXT = "#2b2b29"
MUTED = "#8a8984"
GRID = "#e4e3df"


def operating_point(
    train_scores: np.ndarray, val_scores: np.ndarray, y_val: np.ndarray, percentile: float
):
    """FPR, TPR (= recall) and precision of the validation rows at our threshold."""
    threshold = np.percentile(train_scores, percentile)
    flagged = val_scores > threshold
    tp = int((flagged & (y_val == 1)).sum())
    fp = int((flagged & (y_val == 0)).sum())
    fpr = fp / int((y_val == 0).sum())
    tpr = tp / int((y_val == 1).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    return fpr, tpr, precision


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def main() -> None:
    parser = argparse.ArgumentParser(description="ROC and PR curves on validation rows.")
    parser.add_argument("--node", type=int, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rack-dir", type=Path, default=Path("data/raw/rack0"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    node_data = load_node(args.rack_dir / f"{args.node}.parquet")
    y_val = node_data.y_val
    n_anomalies = int(y_val.sum())
    if n_anomalies == 0:
        raise SystemExit(f"Node {args.node} has no anomalies in its validation window.")
    share = float(y_val.mean())

    print(f"Node {args.node}: training the autoencoders (1-2 minutes)...")
    scores = variant_scores(node_data, args.seed)

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=SURFACE)
    header = f"{'variant':11s} {'ROC-AUC':>8s} {'PR-AUC':>7s}"
    print(f"\n{header}   at our threshold: FPR  recall  precision")

    for variant, (train_scores, val_scores) in scores.items():
        style = STYLES[variant]
        roc_auc = roc_auc_score(y_val, val_scores)
        pr_auc = average_precision_score(y_val, val_scores)
        fpr, tpr, _ = roc_curve(y_val, val_scores)
        precision, recall, _ = precision_recall_curve(y_val, val_scores)
        op_fpr, op_tpr, op_precision = operating_point(
            train_scores, val_scores, y_val, task.DEFAULT_PERCENTILE
        )

        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{variant}  (ROC-AUC {roc_auc:.2f})", **style)
        ax_pr.plot(
            recall, precision, linewidth=2, label=f"{variant}  (PR-AUC {pr_auc:.2f})", **style
        )
        # Our threshold: a marker with a surface-coloured ring so it stands out on the line.
        marker = {"color": style["color"], "markersize": 9, "markeredgecolor": SURFACE}
        ax_roc.plot([op_fpr], [op_tpr], "o", markeredgewidth=2, **marker)
        ax_pr.plot([op_tpr], [op_precision], "o", markeredgewidth=2, **marker)

        print(
            f"{variant:11s} {roc_auc:8.3f} {pr_auc:7.3f}   "
            f"{op_fpr:17.3f}  {op_tpr:6.3f}  {op_precision:9.3f}"
        )

    # Reference lines: what a random score would do.
    ax_roc.plot(
        [0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (2, 3)), label="random (0.50)"
    )
    ax_pr.axhline(
        share, color=MUTED, linewidth=1, linestyle=(0, (2, 3)), label=f"random ({share:.3f})"
    )

    style_axes(
        ax_roc,
        "ROC curve",
        "false-positive rate (normal rows flagged)",
        "true-positive rate (recall)",
    )
    style_axes(
        ax_pr, "Precision-recall curve", "recall", "precision (share of alarms that are real)"
    )
    ax_roc.legend(loc="lower right", frameon=False, labelcolor=TEXT)
    ax_pr.legend(loc="upper right", frameon=False, labelcolor=TEXT)
    fig.suptitle(
        f"Node {args.node}, validation rows: {n_anomalies} anomalies out of {len(y_val)}"
        f" ({100 * share:.1f}%).  Dots = our threshold (98th percentile of training scores).",
        color=TEXT,
        fontsize=11,
    )
    fig.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"curves_node{args.node}_val.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
