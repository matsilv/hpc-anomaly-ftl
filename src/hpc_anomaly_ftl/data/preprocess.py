"""Turn one node's Parquet file into model-ready arrays.

Decisions:
- label `value`: 0 (OK) = normal, 2 (CRITICAL) = anomaly; other values / missing -> dropped
- rows with any missing feature -> dropped (as in the paper)
- per-core CPU temperatures re-indexed by rank, so every node has the same 352 features
- CRITICAL episodes longer than `max_episode_hours` (default 24 h) -> dropped: treated as
  outages/maintenance, not as anomalies to detect; counted in `outage_rows_excluded`
- temporal split per node: first 60% of rows for training, last 40% for test (more real
  anomaly episodes in test than 80/20 on this data)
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
DEFAULT_TRAIN_FRACTION = 0.6  # end of the training period; the test set is the rest
DEFAULT_VAL_FRACTION = 0.1  # last part of the training period, used for model selection
DEFAULT_MAX_EPISODE_HOURS = 24.0
CORE_COL = re.compile(r"^p(?P<socket>\d+)_core(?P<core>\d+)_temp_(?P<stat>avg|std|min|max)$")


@dataclass
class NodeData:
    node_id: int
    feature_names: list[str]
    x_train: np.ndarray  # normal training rows, scaled (float32)
    x_val: np.ndarray  # all validation rows (end of the training period), scaled (float32)
    y_val: np.ndarray  # 1 = anomaly, 0 = normal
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
    # 1. Collect the physical core ids present on each socket, e.g. {"0": {8, 9, ..., 23}}.
    core_ids: dict[str, set[int]] = {}
    for col in df.columns:
        match = CORE_COL.match(col)
        if match:
            socket = match["socket"]
            if socket not in core_ids:
                core_ids[socket] = set()
            core_ids[socket].add(int(match["core"]))

    # 2. Rank them per socket: the smallest id becomes 0, the next 1, and so on.
    rank: dict[str, dict[int, int]] = {}
    for socket, ids in core_ids.items():
        rank[socket] = {}
        for position, core_id in enumerate(sorted(ids)):
            rank[socket][core_id] = position

    # 3. Build the old-name -> new-name mapping for the core columns only.
    new_names: dict[str, str] = {}
    for col in df.columns:
        match = CORE_COL.match(col)
        if match:
            socket = match["socket"]
            position = rank[socket][int(match["core"])]
            new_names[col] = f"p{socket}_core{position}_temp_{match['stat']}"

    return df.rename(columns=new_names)


def long_episode_mask(df: pd.DataFrame, max_rows: int) -> pd.Series:
    """True for rows inside a run of consecutive CRITICAL rows longer than `max_rows`.

    `df` must be sorted by time. Any non-CRITICAL row (OK, other states, missing) ends a run.

    Example with max_rows = 2 (C = CRITICAL, . = anything else):

        label           .  C  C  .  C  C  C  .
        is_critical     F  T  T  F  T  T  T  F
        starts_new_run  T  T  F  T  T  F  F  T   (value differs from the previous row)
        run_id          1  2  2  3  4  4  4  5   (running count of run starts)
        run_length      1  2  2  1  3  3  3  1   (size of the run each row belongs to)
        result          F  F  F  F  T  T  T  F   (critical AND run_length > 2)

    All steps are vectorised pandas operations (no Python loop over rows).
    """
    # 1. Which rows are CRITICAL? Missing labels count as "not critical".
    is_critical = (df[LABEL_COL] == ANOMALY).fillna(False).astype(bool)

    # 2. A new run starts wherever the value changes from the previous row
    #    (the first row always starts a run, because shift() gives NaN there).
    starts_new_run = is_critical != is_critical.shift()

    # 3. Number the runs: the cumulative count of run starts is the same for every row
    #    of a run and increases by 1 at each new run.
    run_id = starts_new_run.cumsum()

    # 4. Length of the run each row belongs to (in rows; one row = 15 minutes).
    run_length = is_critical.groupby(run_id).transform("size")

    # 5. Keep only rows that are CRITICAL and belong to a run longer than the limit.
    return is_critical & (run_length > max_rows)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep OK/CRITICAL rows with all features present, sorted by time.

    Returns the cleaned frame and the number of CRITICAL rows lost to missing features.

    Example (label, then whether any feature is missing):

        label                0    2    3    NA   0    2
        feature missing?     no   no   no   no   no   yes
        has_valid_label      T    T    F    F    T    T     (label is 0 or 2)
        -- keep rows with a valid label: 0, 2, 0, 2
        has_missing_feature  F    F              F    T
        lost_critical        F    F              F    T     (CRITICAL and missing)
        -- keep rows without missing features: 0, 2, 0;  lost = 1
    """
    # 1. Keep only rows labelled OK (0) or CRITICAL (2). Other Nagios states
    #    (e.g. 3 = UNKNOWN) and missing labels are dropped (isin is False for them).
    has_valid_label = df[LABEL_COL].isin([NORMAL, ANOMALY])
    labelled = df[has_valid_label]

    # 2. Find rows where at least one feature (any column except time and label) is missing.
    feature_cols = labelled.columns.drop([TIME_COL, LABEL_COL])
    has_missing_feature = labelled[feature_cols].isna().any(axis=1)

    # 3. Count the anomalies we are about to lose, so the loss can be reported.
    is_critical = labelled[LABEL_COL] == ANOMALY
    lost_critical = int((has_missing_feature & is_critical).sum())

    # 4. Drop rows with missing features, sort by time, renumber rows 0, 1, 2, ...
    complete = labelled[~has_missing_feature]
    cleaned = complete.sort_values(TIME_COL).reset_index(drop=True)
    return cleaned, lost_critical


def temporal_split(df: pd.DataFrame, train_fraction: float = DEFAULT_TRAIN_FRACTION):
    """First `train_fraction` of the (time-sorted) rows for training, the rest for test."""
    cut = int(len(df) * train_fraction)
    return df.iloc[:cut], df.iloc[cut:]


def random_split(df: pd.DataFrame, train_fraction: float, seed: int = 0):
    """Random rows for training, the rest for test (as in the authors' code).

    Only for the "paper-like" comparison: neighbouring 15-minute rows are near-duplicates,
    so a random split leaks information from training into test and hides drift.
    """
    shuffled = np.random.default_rng(seed).permutation(len(df))
    cut = int(len(df) * train_fraction)
    train_rows = np.sort(shuffled[:cut])
    test_rows = np.sort(shuffled[cut:])
    return df.iloc[train_rows], df.iloc[test_rows]


def fit_minmax(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature minimum and range; constant features get range 1 to avoid division by 0."""
    lo = x.min(axis=0)
    span = x.max(axis=0) - lo
    return lo, np.where(span > 0, span, 1.0)


def apply_minmax(
    frame: pd.DataFrame, features: list[str], lo: np.ndarray, span: np.ndarray
) -> np.ndarray:
    """Scale `frame[features]` with given minimum and range. No clipping."""
    x = frame[features].to_numpy()
    return ((x - lo) / span).astype(np.float32)


def load_node(
    path: Path,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    max_episode_hours: float | None = DEFAULT_MAX_EPISODE_HOURS,
    split: str = "temporal",
    split_seed: int = 0,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> NodeData:
    """Load, clean, split and scale one node.

    Our setup (default): temporal split, CRITICAL episodes > 24 h excluded. Rows (in time
    order): training 0-50%, validation 50-60%, test 60-100%. The validation rows are the
    last `val_fraction` of all rows, taken from the end of the training period; they keep
    their labels and are used only to choose between model variants.
    `val_fraction=0` gives no validation set (training 0-60%).
    "Paper-like" comparison: `split="random"`, `train_fraction=0.8`,
    `max_episode_hours=None` (keep all CRITICAL episodes).
    """
    raw = align_core_columns(pd.read_parquet(path))
    raw = raw.sort_values(TIME_COL).reset_index(drop=True)
    if max_episode_hours is None:
        outage = pd.Series(False, index=raw.index)  # keep every CRITICAL episode
    else:
        outage = long_episode_mask(raw, max_rows=int(max_episode_hours * ROWS_PER_HOUR))
    df, lost = clean(raw[~outage])
    if split == "temporal":
        train, test = temporal_split(df, train_fraction)
    elif split == "random":
        train, test = random_split(df, train_fraction, split_seed)
    else:
        raise ValueError(f"split must be 'temporal' or 'random', got {split!r}")
    features = sorted(df.columns.drop([TIME_COL, LABEL_COL]))  # same order on every node

    # Validation = the last `val_fraction` of all rows, taken from the end of the training part.
    n_val = int(len(df) * val_fraction)
    if n_val > 0:
        val = train.iloc[len(train) - n_val :]
        train = train.iloc[: len(train) - n_val]
    else:
        val = train.iloc[0:0]  # empty

    normal_train = train[train[LABEL_COL] == NORMAL]
    lo, span = fit_minmax(normal_train[features].to_numpy())

    return NodeData(
        node_id=int(Path(path).stem),
        feature_names=features,
        x_train=apply_minmax(normal_train, features, lo, span),
        x_val=apply_minmax(val, features, lo, span),
        y_val=(val[LABEL_COL] == ANOMALY).to_numpy().astype(np.int8),
        x_test=apply_minmax(test, features, lo, span),
        y_test=(test[LABEL_COL] == ANOMALY).to_numpy().astype(np.int8),
        train_anomalies_excluded=int((train[LABEL_COL] == ANOMALY).sum()),
        anomalies_lost_to_missing=lost,
        outage_rows_excluded=int(outage.sum()),
    )


# Bump this whenever the preprocessing logic changes, so old cache files are not reused.
CACHE_VERSION = 1
DEFAULT_CACHE_DIR = Path("data/processed")
_ARRAY_FIELDS = ["x_train", "x_val", "y_val", "x_test", "y_test"]
_COUNT_FIELDS = ["train_anomalies_excluded", "anomalies_lost_to_missing", "outage_rows_excluded"]


def cache_path(path: Path, cache_dir: Path, settings: dict) -> Path:
    """Cache file of one node: rack, node and every preprocessing setting in the name."""
    rack = Path(path).parent.name
    parts = [f"v{CACHE_VERSION}", rack, f"node{Path(path).stem}"]
    for key in sorted(settings):
        parts.append(f"{key}-{settings[key]}")
    return cache_dir / ("_".join(parts) + ".npz")


def load_node_cached(
    path: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    max_episode_hours: float | None = DEFAULT_MAX_EPISODE_HOURS,
    split: str = "temporal",
    split_seed: int = 0,
    val_fraction: float = DEFAULT_VAL_FRACTION,
) -> NodeData:
    """Like `load_node`, but stores the result and reuses it.

    Preprocessing with pandas briefly needs ~1.5 GB per node; the cached arrays need
    ~0.1 GB. Running it once per node, before a simulation, keeps the clients small.
    """
    settings = {
        "train_fraction": train_fraction,
        "max_episode_hours": max_episode_hours,
        "split": split,
        "split_seed": split_seed,
        "val_fraction": val_fraction,
    }
    cached = cache_path(path, cache_dir, settings)
    if cached.exists():
        with np.load(cached) as stored:
            values = {}
            for field in _ARRAY_FIELDS:
                values[field] = stored[field]
            for field in _COUNT_FIELDS:
                values[field] = int(stored[field])
            return NodeData(
                node_id=int(stored["node_id"]),
                feature_names=stored["feature_names"].tolist(),
                **values,
            )

    node_data = load_node(path, **settings)
    cache_dir.mkdir(parents=True, exist_ok=True)
    to_store = {"node_id": node_data.node_id, "feature_names": np.array(node_data.feature_names)}
    for field in _ARRAY_FIELDS + _COUNT_FIELDS:
        to_store[field] = getattr(node_data, field)
    temporary = cached.with_name(cached.stem + ".tmp.npz")
    np.savez(temporary, **to_store)
    temporary.replace(cached)  # never leave a half-written cache file behind
    return node_data


def node_files(rack_dir: Path) -> list[Path]:
    """Node Parquet files of a rack, sorted by node number (2, 3, ..., 10, not 10, 2, 3)."""
    files = list(rack_dir.glob("*.parquet"))
    files.sort(key=node_number)
    return files


def node_number(path: Path) -> int:
    return int(path.stem)


def summarise(rack_dir: Path) -> pd.DataFrame:
    rows = []
    for path in node_files(rack_dir):
        node_data = load_node(path)
        rows.append(
            {
                "node": node_data.node_id,
                "features": len(node_data.feature_names),
                "train_normal": len(node_data.x_train),
                "train_anom_excluded": node_data.train_anomalies_excluded,
                "test_rows": len(node_data.x_test),
                "test_anom": int(node_data.y_test.sum()),
                "test_anom_%": round(100 * node_data.y_test.mean(), 2),
                "anom_lost_to_missing": node_data.anomalies_lost_to_missing,
                "outage_rows_excluded": node_data.outage_rows_excluded,
            }
        )
    return pd.DataFrame(rows).set_index("node")


if __name__ == "__main__":
    print(summarise(Path(sys.argv[1])).to_string())
