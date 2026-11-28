"""Turn one node's Parquet file into model-ready arrays.

Decisions (see PROGRESS.md):
- label `value`: 0 (OK) = normal, 2 (CRITICAL) = anomaly; other values / missing -> dropped
- rows with any missing feature -> dropped (as in the paper)
- per-core CPU temperatures re-indexed by rank, so every node has the same 352 features
- CRITICAL episodes longer than `max_episode_hours` (default 24 h) -> dropped: treated as
  outages/maintenance, not as anomalies to detect; counted in `outage_rows_excluded`
- temporal split per node: first 60% of rows for training, last 40% for test (more real
  anomaly episodes in test than 80/20 on this data; see PROGRESS.md)
- training set = normal rows only (the model learns "normal")
- min-max scaling fitted on the node's normal training rows only; test values are not
  clipped, so values outside the training range raise the reconstruction error

Usage (summary table for a rack):
    python -m hpc_anomaly_ftl.data.preprocess data/raw/rack0
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TIME_COL = "timestamp"
LABEL_COL = "value"
NORMAL, ANOMALY = 0, 2
ROWS_PER_HOUR = 4  # 15-minute rows
DEFAULT_TRAIN_FRACTION = 0.6
DEFAULT_MAX_EPISODE_HOURS = 24.0
CORE_COL = re.compile(r"^p(?P<socket>\d+)_core(?P<core>\d+)_temp_(?P<stat>avg|std|min|max)$")


@dataclass
class NodeData:
    node_id: int
    feature_names: list[str]
    x_train: np.ndarray  # normal training rows, scaled (float32)
    x_test: np.ndarray  # all test rows, scaled with the training statistics (float32)
    y_test: np.ndarray  # 1 = anomaly, 0 = normal
    train_anomalies_excluded: int
    anomalies_lost_to_missing: int  # CRITICAL rows dropped because a feature was missing
    outage_rows_excluded: int  # rows in CRITICAL episodes longer than the limit


def align_core_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename per-core temperatures by rank: the k-th active core of a socket -> `core{k}`.

    Nodes have 16 active cores per socket but with different physical ids, so the raw
    column names differ between nodes.
    """
    cores: dict[str, list[int]] = {}
    for col in df.columns:
        if m := CORE_COL.match(col):
            cores.setdefault(m["socket"], []).append(int(m["core"]))
    rank = {s: {c: k for k, c in enumerate(sorted(set(ids)))} for s, ids in cores.items()}

    def new_name(col: str) -> str:
        m = CORE_COL.match(col)
        if not m:
            return col
        return f"p{m['socket']}_core{rank[m['socket']][int(m['core'])]}_temp_{m['stat']}"

    return df.rename(columns=new_name)


def long_episode_mask(df: pd.DataFrame, max_rows: int) -> pd.Series:
    """True for rows inside a run of consecutive CRITICAL rows longer than `max_rows`.

    `df` must be sorted by time. Any non-CRITICAL row (OK, other states, missing) ends a run.
    """
    crit = (df[LABEL_COL] == ANOMALY).fillna(False).astype(bool)
    run_id = (crit != crit.shift()).cumsum()
    run_len = crit.groupby(run_id).transform("size")
    return crit & (run_len > max_rows)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep OK/CRITICAL rows with all features present, sorted by time.

    Returns the cleaned frame and the number of CRITICAL rows lost to missing features.
    """
    df = df[df[LABEL_COL].isin([NORMAL, ANOMALY])]
    features = df.columns.drop([TIME_COL, LABEL_COL])
    missing = df[features].isna().any(axis=1)
    lost = int((missing & (df[LABEL_COL] == ANOMALY)).sum())
    return df[~missing].sort_values(TIME_COL).reset_index(drop=True), lost


def temporal_split(df: pd.DataFrame, train_fraction: float = DEFAULT_TRAIN_FRACTION):
    """First `train_fraction` of the (time-sorted) rows for training, the rest for test."""
    cut = int(len(df) * train_fraction)
    return df.iloc[:cut], df.iloc[cut:]


def fit_minmax(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature minimum and range; constant features get range 1 to avoid division by 0."""
    lo = x.min(axis=0)
    span = x.max(axis=0) - lo
    return lo, np.where(span > 0, span, 1.0)


def load_node(
    path: Path,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    max_episode_hours: float = DEFAULT_MAX_EPISODE_HOURS,
) -> NodeData:
    raw = align_core_columns(pd.read_parquet(path))
    raw = raw.sort_values(TIME_COL).reset_index(drop=True)
    outage = long_episode_mask(raw, max_rows=int(max_episode_hours * ROWS_PER_HOUR))
    df, lost = clean(raw[~outage])
    train, test = temporal_split(df, train_fraction)
    features = sorted(df.columns.drop([TIME_COL, LABEL_COL]))  # same order on every node

    normal_train = train[train[LABEL_COL] == NORMAL]
    lo, span = fit_minmax(normal_train[features].to_numpy())
    scale = lambda frame: ((frame[features].to_numpy() - lo) / span).astype(np.float32)  # noqa: E731

    return NodeData(
        node_id=int(Path(path).stem),
        feature_names=features,
        x_train=scale(normal_train),
        x_test=scale(test),
        y_test=(test[LABEL_COL] == ANOMALY).to_numpy().astype(np.int8),
        train_anomalies_excluded=int((train[LABEL_COL] == ANOMALY).sum()),
        anomalies_lost_to_missing=lost,
        outage_rows_excluded=int(outage.sum()),
    )


def summarise(rack_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(rack_dir.glob("*.parquet"), key=lambda p: int(p.stem)):
        d = load_node(path)
        rows.append(
            {
                "node": d.node_id,
                "features": len(d.feature_names),
                "train_normal": len(d.x_train),
                "train_anom_excluded": d.train_anomalies_excluded,
                "test_rows": len(d.x_test),
                "test_anom": int(d.y_test.sum()),
                "test_anom_%": round(100 * d.y_test.mean(), 2),
                "anom_lost_to_missing": d.anomalies_lost_to_missing,
                "outage_rows_excluded": d.outage_rows_excluded,
            }
        )
    return pd.DataFrame(rows).set_index("node")


if __name__ == "__main__":
    print(summarise(Path(sys.argv[1])).to_string())
