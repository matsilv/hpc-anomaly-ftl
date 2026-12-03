import math

import numpy as np

from hpc_anomaly_ftl.metrics import detection_metrics


def test_metrics_on_a_hand_computed_example() -> None:
    # 8 normal rows, 2 anomalies. Threshold 0.5 flags rows with score > 0.5.
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.1, 0.3, 0.2, 0.6, 0.1, 0.2, 0.9, 0.4])
    m = detection_metrics(y_true, scores, threshold=0.5)
    # flagged: row 5 (normal -> FP) and row 8 (anomaly -> TP); row 9 is missed (FN)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 7)
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert m["tnr"] == 7 / 8
    assert math.isclose(m["false_alarm_rate"], 1 / 8)
    # ranking: anomaly 0.9 beats all 8 normals; anomaly 0.4 beats 7 of 8 -> 15/16
    assert math.isclose(m["roc_auc"], 15 / 16)


def test_auc_does_not_depend_on_threshold() -> None:
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.3, 0.2, 0.8])
    a = detection_metrics(y_true, scores, threshold=0.0)
    b = detection_metrics(y_true, scores, threshold=0.25)  # flags 0.3 (FP) and 0.8 (TP)
    assert a["roc_auc"] == b["roc_auc"]
    assert a["f1"] != b["f1"]


def test_no_anomalies_gives_nan_auc() -> None:
    m = detection_metrics(np.zeros(5, dtype=int), np.arange(5.0), threshold=2.0)
    assert math.isnan(m["roc_auc"])
    assert m["f1"] == 0.0


def test_pr_auc_of_perfect_and_random_scores() -> None:
    y_true = np.array([0] * 98 + [1] * 2)
    perfect = detection_metrics(y_true, y_true.astype(float), threshold=0.5)
    assert perfect["pr_auc"] == 1.0
    assert perfect["anomaly_share"] == 0.02
    constant = detection_metrics(y_true, np.zeros(100), threshold=0.5)
    assert math.isclose(constant["pr_auc"], 0.02)  # no ranking ability = base rate
