"""Anomaly-detection metrics, as reported in the paper (precision, recall, TNR, F1) plus ROC-AUC.

- precision, recall, F1 and TNR depend on the threshold;
- ROC-AUC does not: it measures how well the scores rank anomalies above normal rows,
  over all thresholds, and it does not depend on the share of anomalies (base rate).
"""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def detection_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Metrics for anomaly scores `scores` (higher = more anomalous) against labels `y_true`.

    `y_true`: 1 = anomaly, 0 = normal. A row is predicted anomalous if its score > threshold.
    """
    y_pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tnr": tn / (tn + fp) if tn + fp > 0 else 0.0,  # 1 - false-alarm rate
        "false_alarm_rate": fp / (tn + fp) if tn + fp > 0 else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    # ROC-AUC needs both classes in y_true.
    if 0 < y_true.sum() < len(y_true):
        metrics["roc_auc"] = roc_auc_score(y_true, scores)
    else:
        metrics["roc_auc"] = float("nan")

    result = {}
    for name, value in metrics.items():
        result[name] = float(value)
    return result
