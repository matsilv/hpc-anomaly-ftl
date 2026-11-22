"""Flower ClientApp: one HPC node.

Receives the global weights, trains on its own normal data (train) or measures the
reconstruction error on its held-out data (evaluate), and replies with weights and
metrics. The data never leaves the node; only weights and metrics travel.

The node's logic lives in `local_train` / `local_evaluate`, plain functions that can be
unit-tested and debugged in-process. The `@app` handlers only unpack and pack Messages.
(In a simulation the handlers run inside Ray worker processes, where IDE breakpoints are
not hit.)
"""

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from hpc_anomaly_ftl import config, synthetic, task
from hpc_anomaly_ftl.model import DenseAutoencoder

app = ClientApp()


def _model(arrays: ArrayRecord, context: Context) -> DenseAutoencoder:
    """Model initialised with the received global weights."""
    model = DenseAutoencoder(input_dim=int(config.get(context, "input-dim")))
    model.load_state_dict(arrays.to_torch_state_dict())
    return model


def _local_data(context: Context):
    x = synthetic.node_rows(
        int(context.node_config["partition-id"]),
        n=int(config.get(context, "rows-per-node")),
        dim=int(config.get(context, "input-dim")),
        seed=int(config.get(context, "seed")),
    )
    return synthetic.train_eval_split(x)


def local_train(
    arrays: ArrayRecord, lr: float, server_round: int, context: Context
) -> tuple[ArrayRecord, MetricRecord]:
    """Train the received model on this node's data; return new weights and metrics."""
    model = _model(arrays, context)
    x_train, _ = _local_data(context)
    node_id = int(context.node_config["partition-id"])
    loss = task.train(
        model,
        x_train,
        epochs=int(config.get(context, "local-epochs")),
        batch_size=int(config.get(context, "batch-size")),
        lr=lr,
        # different shuffling per node and per round, but reproducible
        seed=int(config.get(context, "seed")) * 10_000 + server_round * 100 + node_id,
    )
    metrics = MetricRecord({"train_loss": loss, "num-examples": len(x_train)})
    return ArrayRecord(model.state_dict()), metrics


def local_evaluate(arrays: ArrayRecord, context: Context) -> MetricRecord:
    """Mean reconstruction error of the received model on this node's held-out data."""
    model = _model(arrays, context)
    _, x_eval = _local_data(context)
    error = task.reconstruction_errors(model, x_eval).mean().item()
    return MetricRecord({"eval_loss": error, "num-examples": len(x_eval)})


@app.train()
def train(msg: Message, context: Context) -> Message:
    cfg = msg.content["config"]
    arrays, metrics = local_train(
        msg.content["arrays"], float(cfg["lr"]), int(cfg["server-round"]), context
    )
    return Message(content=RecordDict({"arrays": arrays, "metrics": metrics}), reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    metrics = local_evaluate(msg.content["arrays"], context)
    return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)
