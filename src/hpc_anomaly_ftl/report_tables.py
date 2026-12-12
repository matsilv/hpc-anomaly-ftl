"""Generate the LaTeX tables and numbers of the report from the result CSVs.

    python -m hpc_anomaly_ftl.report_tables --results results --out report/generated

Every number in the report comes from the files written here, never typed by hand:
- one `<name>.tex` file per table, containing only the `tabular` environment (the caption
  and label stay in `report/main.tex`, so they can be edited freely);
- `numbers.tex`, with one LaTeX macro per number quoted in the text (e.g. `\\rocFedZ`).

Re-run the script after new experiments and re-upload `report/generated/`.
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

# Columns of the federated comparison, in display order.
METHODS = ["local AE-2", "federated", "centralized", "z-distance"]
METHOD_HEADERS = ["Local AE-2", "Federated", "Centralised", "z-distance"]
AE_VARIANTS = ["AE-0", "AE-1", "AE-2"]
VALIDATION_FILES = {
    "0": "model_selection_val.csv",
    "1": "model_selection_val_rack1.csv",
    "2": "model_selection_val_rack2.csv",
}
# Paired comparisons on the federated nodes: (first, second) -> "first minus second".
PAIRS = [
    ("federated", "local AE-2"),
    ("centralized", "local AE-2"),
    ("centralized", "federated"),
    ("z-distance", "local AE-2"),
    ("z-distance", "federated"),
    ("z-distance", "centralized"),
]
PAIR_NAMES = {
    "local AE-2": "local AE-2",
    "federated": "federated",
    "centralized": "centralised",
    "z-distance": "z-distance",
}


def num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def pct(value: float) -> str:
    """A fraction as a LaTeX percentage, e.g. 0.058 -> 5.8\\%."""
    return f"{100 * value:.1f}\\%"


def tabular(
    align: str, header_rows: list[list[str]], rows: list[list[str]], rule_before: int = -1
) -> str:
    """A booktabs `tabular`; `rule_before` adds a \\midrule before that row index."""
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    for header in header_rows:
        lines.append(" & ".join(header) + " \\\\")
    lines.append("\\midrule")
    for index, row in enumerate(rows):
        if index == rule_before:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def load_local(results: Path) -> pd.DataFrame:
    """Local detectors on the test period, our setup (rack 0)."""
    local = pd.read_csv(results / "local_baseline.csv")
    return local[local["setup"] == "ours"]


def per_node(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Mean over seeds of one metric, per node."""
    return frame.groupby("node")[metric].mean()


def data_table(local: pd.DataFrame) -> str:
    """Test rows and labelled anomalies per node (same for every detector)."""
    z_rows = local[local["variant"] == "z-distance"].sort_values("node")
    rows = []
    for record in z_rows.itertuples():
        anomalies = int(record.tp + record.fn)
        total = int(record.tp + record.fp + record.fn + record.tn)
        share = pct(record.anomaly_share)
        rows.append([str(record.node), record.role, str(total), str(anomalies), share])
    return tabular("rlrrr", [["Node", "Role", "Test rows", "Anomalies", "Share"]], rows)


def local_table(local: pd.DataFrame) -> str:
    """AE-2 (mean over seeds) vs z-distance on the test period, per node."""
    ae = local[local["variant"] == "AE-2"]
    z = local[local["variant"] == "z-distance"]
    columns = [
        per_node(ae, "roc_auc"),
        per_node(z, "roc_auc"),
        per_node(ae, "pr_auc"),
        per_node(z, "pr_auc"),
        per_node(z, "anomaly_share"),
        per_node(ae, "false_alarm_rate"),
        per_node(z, "false_alarm_rate"),
    ]
    rows = []
    for node in columns[0].index:
        values = [column[node] for column in columns]
        rows.append([str(node)] + [num(v) for v in values[:5]] + [pct(v) for v in values[5:]])
    means = [column.mean() for column in columns]
    rows.append(["Mean"] + [num(v) for v in means[:5]] + [pct(v) for v in means[5:]])
    header = [
        "Node",
        "\\multicolumn{2}{c}{ROC-AUC}",
        "\\multicolumn{2}{c}{PR-AUC}",
        "Random",
        "\\multicolumn{2}{c}{False alarms}",
    ]
    subheader = ["", "AE-2", "z", "AE-2", "z", "PR-AUC", "AE-2", "z"]
    return tabular("rrrrrrrr", [header, subheader], rows, rule_before=len(rows) - 1)


def load_validation(results: Path) -> pd.DataFrame:
    """Validation scores of every variant on every rack that has a results file."""
    frames = []
    for rack, filename in VALIDATION_FILES.items():
        path = results / filename
        if path.exists():
            frame = pd.read_csv(path)
            frame["rack"] = rack
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def z_best_count(frame: pd.DataFrame) -> int:
    """Nodes where z-distance has a higher validation ROC-AUC than every AE variant."""
    wide = frame.pivot_table(index="node", columns="variant", values="val_roc_auc")
    return int((wide["z-distance"] > wide[AE_VARIANTS].max(axis=1)).sum())


def validation_row(label: str, frame: pd.DataFrame) -> list[str]:
    means = frame.groupby("variant")["val_roc_auc"].mean()
    n_nodes = frame["node"].nunique()
    values = [num(means[variant]) for variant in AE_VARIANTS + ["z-distance"]]
    return [label, str(n_nodes)] + values + [f"{z_best_count(frame)}/{n_nodes}"]


def validation_table(validation: pd.DataFrame) -> str:
    """Mean validation ROC-AUC per variant and rack."""
    rows = []
    for rack in sorted(validation["rack"].unique()):
        rows.append(validation_row(f"Rack {rack}", validation[validation["rack"] == rack]))
    pooled = validation.copy()
    pooled["node"] = pooled["rack"] + "-" + pooled["node"].astype(str)
    rows.append(validation_row("All", pooled))
    header = ["", "Nodes", "AE-0", "AE-1", "AE-2", "z-distance", "z best"]
    return tabular("lrrrrrr", [header], rows, rule_before=len(rows) - 1)


def paperlike_table(paperlike: pd.DataFrame, local: pd.DataFrame) -> str:
    """Paper-like setup (AE-0) per node, with the anomaly share of our setup for contrast."""
    ours_share = per_node(local[local["variant"] == "z-distance"], "anomaly_share")
    rows = []
    for node, frame in paperlike.groupby("node"):
        rows.append(
            [
                str(node),
                str(frame["seed"].nunique()),
                pct(ours_share[node]),
                pct(frame["anomaly_share"].mean()),
                num(frame["recall"].mean()),
                num(frame["f1"].mean()),
                num(frame["roc_auc"].mean()),
                num(frame["pr_auc"].mean()),
            ]
        )
    header = [
        "Node",
        "Seeds",
        "Share (ours)",
        "Share (paper-like)",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC",
    ]
    return tabular("rrrrrrrr", [header], rows)


def federated_wide(local: pd.DataFrame, federated: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One column per method, one row per federated node (mean over seeds)."""
    nodes = sorted(federated["node"].unique())
    columns = {
        "local AE-2": per_node(local[local["variant"] == "AE-2"], metric),
        "federated": per_node(federated[federated["mode"] == "federated"], metric),
        "centralized": per_node(federated[federated["mode"] == "centralized"], metric),
        "z-distance": per_node(local[local["variant"] == "z-distance"], metric),
    }
    return pd.DataFrame(columns).loc[nodes, METHODS]


def federated_table(local: pd.DataFrame, federated: pd.DataFrame) -> str:
    """Per-node test ROC-AUC of the four detectors, then means of every metric."""
    roc = federated_wide(local, federated, "roc_auc")
    rows = []
    for node in roc.index:
        rows.append([str(node)] + [num(roc.loc[node, method]) for method in METHODS])
    summary = [
        ("Mean ROC-AUC", "roc_auc", num),
        ("Mean PR-AUC", "pr_auc", num),
        ("Mean F1", "f1", num),
        ("Mean false alarms", "false_alarm_rate", pct),
    ]
    first_summary = len(rows)
    for label, metric, formatter in summary:
        means = federated_wide(local, federated, metric).mean()
        rows.append([label] + [formatter(means[method]) for method in METHODS])
    return tabular("lrrrr", [["Node"] + METHOD_HEADERS], rows, rule_before=first_summary)


def paired_comparisons(roc: pd.DataFrame) -> list[dict]:
    """Mean difference, nodes won and Wilcoxon signed-rank p-value for each pair."""
    comparisons = []
    for first, second in PAIRS:
        difference = roc[first] - roc[second]
        comparisons.append(
            {
                "first": first,
                "second": second,
                "mean": difference.mean(),
                "wins": int((difference > 0).sum()),
                "nodes": len(difference),
                "p": wilcoxon(roc[first], roc[second]).pvalue,
            }
        )
    return comparisons


def paired_table(comparisons: list[dict]) -> str:
    rows = []
    for c in comparisons:
        rows.append(
            [
                f"{PAIR_NAMES[c['first']]} $-$ {PAIR_NAMES[c['second']]}",
                f"${c['mean']:+.3f}$",
                f"{c['wins']}/{c['nodes']}",
                num(c["p"], 2),
            ]
        )
    header = ["Comparison (ROC-AUC)", "Mean difference", "Nodes better", "Wilcoxon $p$"]
    return tabular("lrrr", [header], rows)


def report_numbers(
    local: pd.DataFrame,
    validation: pd.DataFrame,
    paperlike: pd.DataFrame,
    federated: pd.DataFrame,
    comparisons: list[dict],
) -> dict[str, str]:
    """Numbers quoted in the text, as macro name -> formatted value."""
    ae = local[local["variant"] == "AE-2"]
    z = local[local["variant"] == "z-distance"]
    values = {
        "nNodesLocal": str(z["node"].nunique()),
        "rocLocalAE": num(per_node(ae, "roc_auc").mean()),
        "rocLocalZ": num(per_node(z, "roc_auc").mean()),
        "faLocalAE": pct(per_node(ae, "false_alarm_rate").mean()),
        "faLocalZ": pct(per_node(z, "false_alarm_rate").mean()),
        "seedStdLocalAE": num(ae.groupby("node")["roc_auc"].std().mean()),
        "nZBetterLocal": str(int((per_node(z, "roc_auc") > per_node(ae, "roc_auc")).sum())),
        "shareTestMin": pct(z["anomaly_share"].min()),
        "shareTestMax": pct(z["anomaly_share"].max()),
        "sharePaperlikeMin": pct(paperlike.groupby("node")["anomaly_share"].mean().min()),
        "sharePaperlikeMax": pct(paperlike.groupby("node")["anomaly_share"].mean().max()),
    }

    pooled = validation.copy()
    pooled["node"] = pooled["rack"] + "-" + pooled["node"].astype(str)
    val_means = pooled.groupby("variant")["val_roc_auc"].mean()
    values["nValNodes"] = str(pooled["node"].nunique())
    values["nValRacks"] = str(validation["rack"].nunique())
    values["nZBestVal"] = str(z_best_count(pooled))
    values["valRocAEzero"] = num(val_means["AE-0"])
    values["valRocAEone"] = num(val_means["AE-1"])
    values["valRocAEtwo"] = num(val_means["AE-2"])
    values["valRocZ"] = num(val_means["z-distance"])

    roc = federated_wide(local, federated, "roc_auc").mean()
    false_alarms = federated_wide(local, federated, "false_alarm_rate").mean()
    macro_suffix = {
        "local AE-2": "Local",
        "federated": "Federated",
        "centralized": "Central",
        "z-distance": "Z",
    }
    values["nNodesFed"] = str(federated["node"].nunique())
    for method in METHODS:
        values["rocFed" + macro_suffix[method]] = num(roc[method])
        values["faFed" + macro_suffix[method]] = pct(false_alarms[method])
    for c in comparisons:
        name = macro_suffix[c["first"]] + macro_suffix[c["second"]]
        values["diff" + name] = f"${c['mean']:+.3f}$"
        values["wins" + name] = f"{c['wins']}/{c['nodes']}"
        values["p" + name] = num(c["p"], 2)
    return values


def numbers_tex(values: dict[str, str]) -> str:
    lines = ["% Generated by hpc_anomaly_ftl.report_tables. Do not edit by hand."]
    for name, value in values.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("report/generated"))
    args = parser.parse_args()

    local = load_local(args.results)
    validation = load_validation(args.results)
    paperlike = pd.read_csv(args.results / "local_baseline_paperlike.csv")
    federated = pd.read_csv(args.results / "federated.csv")
    comparisons = paired_comparisons(federated_wide(local, federated, "roc_auc"))

    tables = {
        "data": data_table(local),
        "local": local_table(local),
        "validation": validation_table(validation),
        "paperlike": paperlike_table(paperlike, local),
        "federated": federated_table(local, federated),
        "paired": paired_table(comparisons),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    header = "% Generated by hpc_anomaly_ftl.report_tables. Do not edit by hand.\n"
    for name, content in tables.items():
        (args.out / f"{name}.tex").write_text(header + content)
    values = report_numbers(local, validation, paperlike, federated, comparisons)
    (args.out / "numbers.tex").write_text(numbers_tex(values))
    print(f"Wrote {len(tables)} tables and {len(values)} numbers to {args.out}")


if __name__ == "__main__":
    main()
