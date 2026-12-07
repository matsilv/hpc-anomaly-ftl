import math

from flwr.app import MetricRecord, RecordDict

from hpc_anomaly_ftl.server_app import aggregate_evaluate_metrics


def _reply(rows: int, loss: float, has_anomalies: float, roc: float, pr: float) -> RecordDict:
    metrics = MetricRecord(
        {
            "num-examples": rows,
            "eval_loss": loss,
            "val_has_anomalies": has_anomalies,
            "val_roc_auc": roc,
            "val_pr_auc": pr,
        }
    )
    return RecordDict({"metrics": metrics})


def test_aucs_are_averaged_only_over_nodes_with_validation_anomalies() -> None:
    replies = [
        _reply(rows=100, loss=0.2, has_anomalies=1.0, roc=0.8, pr=0.3),
        _reply(rows=300, loss=0.4, has_anomalies=1.0, roc=0.6, pr=0.1),
        _reply(rows=600, loss=0.1, has_anomalies=0.0, roc=0.0, pr=0.0),  # no anomalies
    ]
    result = aggregate_evaluate_metrics(replies, "num-examples")
    assert math.isclose(result["eval_loss"], (0.2 * 100 + 0.4 * 300 + 0.1 * 600) / 1000)
    assert math.isclose(result["val_roc_auc"], (0.8 * 100 + 0.6 * 300) / 400)  # node 3 ignored
    assert math.isclose(result["val_pr_auc"], (0.3 * 100 + 0.1 * 300) / 400)
    assert result["nodes_with_val_anomalies"] == 2


def test_no_node_with_validation_anomalies_gives_loss_only() -> None:
    result = aggregate_evaluate_metrics([_reply(50, 0.3, 0.0, 0.0, 0.0)], "num-examples")
    assert math.isclose(result["eval_loss"], 0.3)
    assert "val_roc_auc" not in result
