"""Tests for preprocessing, on small synthetic node files shaped like the M100 Parquets."""

from pathlib import Path

import numpy as np
import pandas as pd

from hpc_anomaly_ftl.data.preprocess import align_core_columns, clean, load_node


def _node_frame(core_ids: list[int], labels: list, n: int | None = None) -> pd.DataFrame:
    n = n or len(labels)
    rng = np.random.default_rng(0)
    data = {"timestamp": pd.date_range("2021-01-01", periods=n, freq="15min", tz="UTC")}
    data["ambient_avg"] = rng.uniform(20, 30, n)
    for c in core_ids:
        data[f"p0_core{c}_temp_avg"] = rng.uniform(40, 60, n)
    data["value"] = pd.array(labels, dtype="Int32")
    return pd.DataFrame(data)


def test_core_columns_aligned_by_rank() -> None:
    a = align_core_columns(_node_frame([8, 9, 12], [0, 0]))
    b = align_core_columns(_node_frame([4, 5, 22], [0, 0]))
    assert list(a.columns) == list(b.columns)
    assert "p0_core0_temp_avg" in a.columns and "p0_core2_temp_avg" in a.columns


def test_clean_keeps_ok_and_critical_with_complete_features() -> None:
    df = _node_frame([0], [0, 2, 3, None, 0, 2])
    df.loc[5, "ambient_avg"] = np.nan  # a CRITICAL row with a missing feature
    out, lost = clean(df)
    assert out["value"].tolist() == [0, 2, 0]
    assert lost == 1


def test_load_node_split_scaling_and_labels(tmp_path: Path) -> None:
    labels = [0] * 70 + [2] * 10 + [0] * 15 + [2] * 5  # 100 rows; anomalies in train and test
    df = _node_frame([3, 7], labels)
    df.loc[95:, "ambient_avg"] = 100.0  # test values far above the training range
    path = tmp_path / "5.parquet"
    df.to_parquet(path)

    node_data = load_node(path, train_fraction=0.8, val_fraction=0)
    assert node_data.node_id == 5
    assert node_data.train_anomalies_excluded == 10
    assert len(node_data.x_train) == 70  # normal training rows only
    assert len(node_data.x_test) == 20 and node_data.y_test.sum() == 5  # temporal: last 20 rows
    assert node_data.x_train.min() >= 0 and node_data.x_train.max() <= 1  # fitted on these rows
    ambient_col = node_data.feature_names.index("ambient_avg")
    assert node_data.x_test[:, ambient_col].max() > 1  # not clipped: out-of-range stays visible
    assert node_data.x_train.dtype == np.float32


def test_long_critical_episodes_are_excluded(tmp_path: Path) -> None:
    # 1-hour episode (4 rows) is kept as anomaly; 2-day episode (192 rows) is an outage.
    labels = [0] * 100 + [2] * 4 + [0] * 100 + [2] * 192 + [0] * 104
    path = tmp_path / "7.parquet"
    _node_frame([0, 1], labels).to_parquet(path)
    node_data = load_node(path, train_fraction=0.6, max_episode_hours=24, val_fraction=0)
    assert node_data.outage_rows_excluded == 192
    total_anomalies = node_data.train_anomalies_excluded + int(node_data.y_test.sum())
    assert total_anomalies == 4


def test_paper_like_random_split_keeps_outages(tmp_path: Path) -> None:
    labels = [0] * 100 + [2] * 192 + [0] * 108  # one 2-day CRITICAL episode
    path = tmp_path / "8.parquet"
    _node_frame([0, 1], labels).to_parquet(path)
    node_data = load_node(
        path, train_fraction=0.8, max_episode_hours=None, split="random", val_fraction=0
    )
    assert node_data.outage_rows_excluded == 0
    assert len(node_data.x_test) == 80
    total_anomalies = node_data.train_anomalies_excluded + int(node_data.y_test.sum())
    assert total_anomalies == 192
    assert 0 < node_data.y_test.sum() < 80  # random split: anomalies on both sides


def test_train_validation_test_split_is_temporal(tmp_path: Path) -> None:
    # 100 rows: anomalies at rows 52-53 (validation) and 80-81 (test).
    labels = [0] * 52 + [2] * 2 + [0] * 26 + [2] * 2 + [0] * 18
    path = tmp_path / "9.parquet"
    _node_frame([0, 1], labels).to_parquet(path)
    node_data = load_node(path, train_fraction=0.6, val_fraction=0.1)
    assert len(node_data.x_train) == 50  # rows 0-49, all normal
    assert len(node_data.x_val) == 10 and node_data.y_val.sum() == 2  # rows 50-59
    assert len(node_data.x_test) == 40 and node_data.y_test.sum() == 2  # rows 60-99
