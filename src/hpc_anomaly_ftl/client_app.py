"""Flower ClientApp: one HPC node.

Receives the global weights and the run settings from the server, trains on its own
normal data (train) or scores its own validation rows (evaluate), and replies with
weights and/or metrics. The data never leaves the node; only weights and metrics travel.

The node's logic lives in `local_train` / `local_evaluate`, plain functions that can be
unit-tested and debugged in-process. The `@app` handlers only unpack and pack Messages.
(In a simulation the handlers run inside Ray worker processes, where IDE breakpoints are
not hit.)
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from sklearn.metrics import average_precision_score, roc_auc_score

from hpc_anomaly_ftl import synthetic, task
from hpc_anomaly_ftl.data.preprocess import NodeData, load_node_cached
from hpc_anomaly_ftl.model import DenseAutoencoder

app = ClientApp()


@lru_cache(maxsize=1)
def _load_m100_node(rack_dir: str, node: int, cache_dir: str) -> NodeData:
    """Load one real node from the preprocessed cache (once per worker process).

    The experiment script fills the cache before the simulation starts, so clients only
    read small arrays and never run the memory-hungry pandas preprocessing.
    """
    return load_node_cached(Path(rack_dir) / f"{node}.parquet", cache_dir=Path(cache_dir))


def _synthetic_node(cfg: ConfigRecord, partition_id: int) -> NodeData:
    """Synthetic normal rows (no anomalies), shaped like a NodeData."""
    x = synthetic.node_rows(
        partition_id,
        n=int(cfg["rows-per-node"]),
        dim=int(cfg["input-dim"]),
        seed=int(cfg["seed"]),
    ).numpy()
    x_train, x_val = synthetic.train_eval_split(x)
    no_labels = np.zeros(len(x_val), dtype=np.int8)
    empty = np.zeros((0, x.shape[1]), dtype=np.float32)
    return NodeData(
        node_id=partition_id,
        feature_names=[],
        x_train=x_train,
        x_val=x_val,
        y_val=no_labels,
        x_test=empty,
        y_test=np.zeros(0, dtype=np.int8),
        train_anomalies_excluded=0,
        anomalies_lost_to_missing=0,
        outage_rows_excluded=0,
    )


def node_data_for(cfg: ConfigRecord, partition_id: int) -> NodeData:
    """This client's data: a real M100 node or a synthetic one."""
    if cfg["data"] == "m100":
        nodes = list(cfg["nodes"])
        return _load_m100_node(
            str(cfg["rack-dir"]), int(nodes[partition_id]), str(cfg["cache-dir"])
        )
    return _synthetic_node(cfg, partition_id)


def _model(arrays: ArrayRecord, cfg: ConfigRecord, input_dim: int) -> DenseAutoencoder:
    """Model initialised with the received global weights."""
    model = DenseAutoencoder(input_dim=input_dim, latent=int(cfg["latent"]))
    model.load_state_dict(arrays.to_torch_state_dict())
    return model


def local_train(
    arrays: ArrayRecord, cfg: ConfigRecord, partition_id: int
) -> tuple[ArrayRecord, MetricRecord]:
    """Train the received model on this node's normal rows; return new weights and metrics."""
    data = node_data_for(cfg, partition_id)
    x_train = torch.from_numpy(data.x_train)
    model = _model(arrays, cfg, x_train.shape[1])
    server_round = int(cfg["server-round"])
    loss = task.train(
        model,
        x_train,
        epochs=int(cfg["local-epochs"]),
        batch_size=int(cfg["batch-size"]),
        lr=float(cfg["lr"]),
        # different shuffling per node and per round, but reproducible
        seed=int(cfg["seed"]) * 10_000 + server_round * 100 + partition_id,
    )
    metrics = MetricRecord({"train_loss": loss, "num-examples": len(x_train)})
    return ArrayRecord(model.state_dict()), metrics


def local_evaluate(arrays: ArrayRecord, cfg: ConfigRecord, partition_id: int) -> MetricRecord:
    """Score this node's validation rows with the received (global) model.

    Reports the mean plain reconstruction error ("eval_loss") and the validation ROC-AUC
    and PR-AUC of the normalised score, with the per-feature scale computed on this node's
    own training rows. Flower requires every node to reply with the SAME metric keys, so a
    node without anomalies in its validation rows (AUC undefined) sends 0 for the AUCs and
    `val_has_anomalies = 0`; the server averages the AUCs only over nodes with value 1
    (see `server_app.aggregate_evaluate_metrics`).
    """
    data = node_data_for(cfg, partition_id)
    x_train = torch.from_numpy(data.x_train)
    x_val = torch.from_numpy(data.x_val)
    model = _model(arrays, cfg, x_train.shape[1])

    values = {
        "eval_loss": task.reconstruction_errors(model, x_val).mean().item(),
        "num-examples": len(x_val),
        "val_has_anomalies": 0.0,
        "val_roc_auc": 0.0,
        "val_pr_auc": 0.0,
    }
    n_anomalies = int(data.y_val.sum())
    if 0 < n_anomalies < len(data.y_val):
        scale = task.feature_error_scale(model, x_train)
        scores = task.normalized_reconstruction_errors(model, x_val, scale).numpy()
        values["val_has_anomalies"] = 1.0
        values["val_roc_auc"] = roc_auc_score(data.y_val, scores)
        values["val_pr_auc"] = average_precision_score(data.y_val, scores)
    return MetricRecord(values)


def _partition_id(context: Context) -> int:
    return int(context.node_config["partition-id"])


@app.train()
def train(msg: Message, context: Context) -> Message:
    torch.set_num_threads(1)  # several clients share the CPU in a simulation
    arrays, metrics = local_train(
        msg.content["arrays"], msg.content["config"], _partition_id(context)
    )
    return Message(content=RecordDict({"arrays": arrays, "metrics": metrics}), reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    torch.set_num_threads(1)
    metrics = local_evaluate(msg.content["arrays"], msg.content["config"], _partition_id(context))
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)
