# hpc-anomaly-ftl

A small, CPU-only re-implementation (PyTorch + [Flower](https://flower.ai)) of the federated
part of the federated transfer learning method of Farooq, Milano and Borghesi (2026) for
anomaly detection on the nodes of the Marconi100 supercomputer, evaluated on public data.

The code covers local, federated (FedAvg) and centralised autoencoders, a model-free baseline,
and the scripts that produce every result file and every table of the report. Transfer of the
federated model to unseen nodes (with selective unfreezing of encoder layers) is the planned
next step: the freezing/re-initialisation utilities exist (`transfer.py`), but no transfer
experiment has been run yet.

## Methods

- **Autoencoder**: dense, hidden layers 100-80-60-40, latent size 20 (or 8), sigmoid output,
  RMSprop with learning rate 1e-3, MSE loss, 10 epochs, batch size 32 (`model.py`, `task.py`).
- **Scores**: AE-0 = plain reconstruction MSE; AE-1 = per-feature normalised error (each
  feature's squared error divided by its mean on the normal training rows); AE-2 = AE-1 with
  latent size 8. AE-2 was chosen on the validation period.
- **z-distance**: mean squared z-score of a row against the node's normal training rows. It is
  the normalised reconstruction error of a "model" that always outputs the training mean.
- **Threshold**: 98th percentile of the scores of each node's normal training rows. ROC-AUC
  and PR-AUC (average precision) are the main metrics; F1 is low for every detector because
  anomalies are rare (0.2-1.5% of the test rows).
- **Federated**: FedAvg over the 10 federated nodes, all nodes in every round, 10 rounds of
  1 local epoch, weights averaged by number of training rows (Flower simulation).
- **Centralised**: one autoencoder trained for 10 epochs on the pooled rows of the same nodes
  (non-private reference).

Differences from the reference study: learning rate (1e-6 there), temporal instead of random
split, long outages removed, percentile threshold instead of a fixed one (0.5 on the MSE),
model selection on a validation period, fewer features (public data). The results are
therefore not directly comparable with the paper's F1 values.

## Setup

Python >= 3.11 and [uv](https://docs.astral.sh/uv/). PyTorch is installed from the CPU-only
wheel index (see `pyproject.toml`).

```bash
uv sync
```

## Reproducing the results

Run from the repository root. Every script logs to MLflow (`mlflow.db` in the working
directory; browse it with `uv run mlflow ui`) and writes a CSV in `results/`.

```bash
# 1. Data: racks 0, 1 and 2 into data/raw/rack0, rack1, rack2
uv run python -m hpc_anomaly_ftl.data.download --rack 0
uv run python -m hpc_anomaly_ftl.data.download --rack 1
uv run python -m hpc_anomaly_ftl.data.download --rack 2

# 2. Model selection on the validation period -> results/model_selection_val*.csv
uv run python -m hpc_anomaly_ftl.model_selection
uv run python -m hpc_anomaly_ftl.model_selection --rack-dir data/raw/rack1
uv run python -m hpc_anomaly_ftl.model_selection --rack-dir data/raw/rack2

# 3. Local detectors on the test period, rack 0 (AE-2 x 3 seeds + z-distance)
#    -> results/local_baseline.csv
uv run python -m hpc_anomaly_ftl.baselines

# 4. Federated and centralised AE-2 on the 10 federated nodes (3 seeds each)
#    -> results/federated.csv
uv run python -m hpc_anomaly_ftl.federated --mode federated
uv run python -m hpc_anomaly_ftl.federated --mode centralized

# 5. Report tables and numbers -> report/generated/
uv run python -m hpc_anomaly_ftl.report_tables
```

Optional diagnostics: `diagnostics.py` (model-free distances, long training),
`plot_curves.py` (validation ROC and PR curves of one node), and a "paper-like" setup
(random split, outages kept) used only to understand the gap with the reference study:

```bash
uv run python -m hpc_anomaly_ftl.baselines --setup paper-like --variants AE-0 \
    --out results/local_baseline_paperlike.csv
```

VS Code users will find a launch configuration for each of these commands in
`.vscode/launch.json`.

Notes:

- The federated runs use a Ray-based Flower simulation, with one process per seed and at most
  `--max-parallel 4` clients at the same time (enough for a 16 GB laptop). Preprocessed nodes
  are cached in `data/processed/`. On Windows, Ray may print "access violation" traces at
  shutdown; they are harmless.
- Results depend slightly on the degree of parallelism of the simulation (we observed
  differences of a few hundredths of ROC-AUC on single nodes); all reported runs use
  `--max-parallel 4`.

## Report

`report/main.tex` is a short informal report of the findings (LaTeX, built on Overleaf). Its
tables and quoted numbers are generated from `results/*.csv` by `report_tables.py` and never
typed by hand. To rebuild: run step 5 above, then compile `report/main.tex` with its
`references.bib` and `generated/` folder.

## Repository layout

```
src/hpc_anomaly_ftl/
  data/download.py      download and extract one rack from Zenodo (MD5-checked)
  data/preprocess.py    cleaning, alignment, split, scaling, per-node cache
  data/partition.py     federated / held-out nodes of rack 0
  model.py              dense autoencoder
  task.py               training, reconstruction errors, normalised scores, threshold
  metrics.py            precision, recall, F1, false alarms, ROC-AUC, PR-AUC
  transfer.py           freeze / re-initialise layers of a global model
  client_app.py         Flower ClientApp (one HPC node)
  server_app.py         Flower ServerApp (FedAvg) and metric aggregation
  config.py             settings shared by server and clients
  model_selection.py    detector variants on the validation period
  baselines.py          local detectors on the test period
  federated.py          federated and centralised runs
  diagnostics.py        model-free distances, long-training diagnostic
  plot_curves.py        validation ROC / PR curves
  report_tables.py      LaTeX tables and numbers for the report
results/                result CSVs (inputs of the report)
report/                 report source
tests/                  unit tests (synthetic data)
```

## Development

```bash
uv run pytest              # tests
uv run ruff check .        # lint
uv run pre-commit install  # git hooks (ruff, formatting, file checks)
```

## Reference

E. Farooq, M. Milano, A. Borghesi, *Federated transfer learning for anomaly detection in HPC
systems: First real-world validation on a tier-0 supercomputer*, Expert Systems with
Applications, vol. 298, 2026. DOI: [10.1016/j.eswa.2025.129754](https://doi.org/10.1016/j.eswa.2025.129754).
Authors' repository: <https://github.com/EmmenFarooq/ftl-hpc-anomaly-detection> (used as a
reference only; no code is copied).

## License

Code: MIT, see [LICENSE](LICENSE). Data: CC BY 4.0, from the Zenodo record above.
