"""Flower ServerApp: FedAvg over the participating nodes."""

import torch
from flwr.app import ArrayRecord, Context, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, Result

from hpc_anomaly_ftl import config
from hpc_anomaly_ftl.model import DenseAutoencoder

app = ServerApp()


def aggregate_evaluate_metrics(records: list[RecordDict], weighting_key: str) -> MetricRecord:
    """Average the nodes' evaluation metrics.

    - "eval_loss": weighted by the number of validation rows of every node;
    - "val_roc_auc", "val_pr_auc": weighted average over the nodes that HAVE anomalies in
      their validation rows ("val_has_anomalies" = 1); the others report 0, which must not
      pull the average down.
    """
    loss_sum, loss_weight = 0.0, 0.0
    roc_sum, pr_sum, auc_weight = 0.0, 0.0, 0.0
    labelled_nodes = 0
    for record in records:
        metrics = next(iter(record.metric_records.values()))
        weight = float(metrics[weighting_key])
        loss_sum += float(metrics["eval_loss"]) * weight
        loss_weight += weight
        if float(metrics["val_has_anomalies"]) == 1.0:
            roc_sum += float(metrics["val_roc_auc"]) * weight
            pr_sum += float(metrics["val_pr_auc"]) * weight
            auc_weight += weight
            labelled_nodes += 1

    aggregated = {"eval_loss": loss_sum / loss_weight, "nodes_with_val_anomalies": labelled_nodes}
    if auc_weight > 0:
        aggregated["val_roc_auc"] = roc_sum / auc_weight
        aggregated["val_pr_auc"] = pr_sum / auc_weight
    return MetricRecord(aggregated)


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
        evaluate_metrics_aggr_fn=aggregate_evaluate_metrics,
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
