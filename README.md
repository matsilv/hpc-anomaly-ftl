# hpc-anomaly-ftl

Work in progress. A small, CPU-only re-implementation (PyTorch + Flower) of the federated
transfer learning method of Farooq, Milano and Borghesi (2026) for anomaly detection on
Marconi100 nodes, extended with **selective unfreezing of encoder layers** during transfer.

## Reference

E. Farooq, M. Milano, A. Borghesi, *Federated transfer learning for anomaly detection in HPC
systems: First real-world validation on a tier-0 supercomputer*, Expert Systems with
Applications, vol. 298, 2026. DOI: [10.1016/j.eswa.2025.129754](https://doi.org/10.1016/j.eswa.2025.129754).
Authors' repository: <https://github.com/EmmenFarooq/ftl-hpc-anomaly-detection> (used as a
reference only; no code is copied).

## Development

```bash
uv sync                    # create .venv with dev tools
uv run pytest              # run tests
uv run ruff check .        # lint
uv run pre-commit install  # enable git hooks
```

## License

MIT, see [LICENSE](LICENSE).
