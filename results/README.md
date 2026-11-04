## `results/` — experiment run records

Stores collected run artifacts and example run bundles. These are outputs or
records, not code that creates results, so generated files are not listed one
by one.

### `results/examples/`

Contains five example bundles: `fedAvg_results_no_toxic`,
`fedProx_results_no_toxic`, `flower_results_toxic`,
`m4ml_results_no_toxic`, and `m4ml_results_toxic`. Each bundle includes a
Compose configuration copy, GPU telemetry and/or run logs, and a Prometheus
storage directory. These are example records of the corresponding
Flower/M4ML and toxic/non-toxic experiments; their individual logs, CSVs,
copied configs, and Prometheus database files are generated/captured run
artifacts and are intentionally not enumerated.

### `results/runs/`

Destination for run-specific captures produced by
`tests/integration/check.sh`. The current script selects
`deploy/compose/mnist/fedprox_standard20.yaml`, copies that Compose file and
`benchmarks/baselines/fedprox/pyproject.toml` into the fixed run directory
`20_clients_MNIST_0_0_standard`, starts the Compose deployment, writes a
processed `superlink` Docker log there, then stops and removes the Compose
services/volumes. The script's current implementation does not itself collect
GPU telemetry or export Prometheus metrics. Files in `results/runs/` are
generated per-run artifacts and are excluded from the file-by-file inventory.
