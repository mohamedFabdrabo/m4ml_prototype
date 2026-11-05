

## `experiments/` — evaluation runner, analysis tools and reference measurements

See [EVALUATION_PLAN.md](EVALUATION_PLAN.md) for the paper-derived run matrix
and the runner plan this directory implements.

### Evaluation runner: `run_experiments.py`

One script, one config file. It turns a condition into generated Docker
Compose files (modelled on `deploy/compose/mnist/fedprox_standard.yaml`,
`fedprox_node.yaml` and `fedbn_standard.yaml`). By default it only generates
the run directory and Compose files so they can be transferred and run on
servers later. Pass `--run` to have the script start them, wait for the Flower
run, collect logs and metrics, and remove only that run's Compose project.

Generation requirements: Python 3.10+ with `pyyaml`, the Java app installed
(`gradle installDist` -> `app/build/install/app`), and the parquet datasets
under `benchmarks/datasets/` (see `experiments.yaml`). To use `--run` or start
the generated Compose files manually, Docker Compose v2 is required. Compose
builds the Flower and RabbitMQ images from `deploy/docker/Dockerfile_fedprox`
and `deploy/docker/Dockerfile_rabbit` as part of `up`; no separate image-build
command is needed. Flower is pinned to `1.39.0` across the generated app
configuration and Docker images. Recreate existing containers after regenerating
the Compose files so they use the rebuilt pinned image. Each server needs the
repository checkout, Java app and datasets.

On PowerShell, run the generated Compose file directly from the repository
checkout; no `REPO_ROOT` environment variable or separate image build is needed:

```powershell
docker compose -f results\runs\<experiment>\<case>\<run-id>\compose\server1.yaml up -d
```

```powershell
# show the 164 paper cases and any validation problems, without running
python experiments\run_experiments.py --experiment all --list

# generate Compose files for one condition (does not contact Docker)
python experiments\run_experiments.py --experiment scalability --dataset mnist --clients 10 `
  --algorithm fedprox --system matchfl --rounds 100

# non-IID + stragglers with network impairment through Toxiproxy
python experiments\run_experiments.py --dataset mnist --clients 20 --algorithm fedbn --system flower `
  --partition dirichlet --alpha 0.1 --straggler-fraction 0.5 `
  --proxy --bandwidth-kbps 2000 --latency-ms 300 --jitter-ms 50 --proxy-client-fraction 0.5

# a whole experiment (filters narrow it down), or everything
python experiments\run_experiments.py --experiment non_iid --dataset mnist
python experiments\run_experiments.py --experiment all

# opt in to starting containers and running the experiment
python experiments\run_experiments.py --experiment stragglers --run
```

### Collect results from the generated node Compose file

The node Compose file routes client RabbitMQ traffic through Toxiproxy. Its
Prometheus service is available at `http://127.0.0.1:9090` and stores its
time-series database under `deploy/compose/logs/prometheus/`. Record the start
time before bringing the services up, then collect results after training
finishes but before running `docker compose down`:

```powershell
$compose = ".\deploy\compose\node-compose\node_standard.generated.yaml"
$startedAt = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$runId = Get-Date -Format "yyyyMMdd-HHmmss"
docker compose -f $compose up -d
# Wait for "Run finished ..." in the superlink logs.
python .\experiments\collect_compose_results.py --compose-file $compose `
  --start-time $startedAt --output "results\runs\manual\$runId"
docker compose -f $compose down
```

The collector saves the Compose file and resolved configuration, per-service
logs, parsed training metrics, a run status, and Toxiproxy sent/received byte
counters as `prometheus.csv` under the selected output directory.
`network_summary.json` reports the observed byte-counter deltas per direction
and proxy. These are byte measurements, not message counts. The Prometheus
port is bound to localhost only.

All defaults live in [experiments.yaml](experiments.yaml): servers (Docker
contexts, repo path on each host, routable address of the primary server),
datasets, per-algorithm hyper-parameters, resources, proxy profile, MatchFL
query/metadata and the paper matrix. A fully specified
`--dataset --clients --algorithm --system` runs a single case; otherwise
`--experiment` expands the matrix and the other options act as filters.

Generated Compose files use paths relative to their location for repository
assets and image build contexts, instead of embedding the path from the machine
that generated them. Keep the run directory under
`results/runs/<experiment>/<case>/<run-id>` in each server's repository
checkout, and copy the complete run directory if transferring it. For example,
on Linux:

```sh
docker compose -f results/runs/<experiment>/<case>/<run-id>/compose/server1.yaml up -d
```

Generated run artifacts such as `pyproject.toml` and proxy configuration are
mounted through paths relative to `compose/<server>.yaml`, so keep the run
directory structure intact when copying it. Explicit absolute paths in the
configuration that point outside the repository remain absolute and must exist
at the same path on the server.

How it maps onto the existing setup:

- The Flower app (`benchmarks/baselines/fedprox`) partitions data inside each
  client from `dataset.alpha`/`seed`; the runner writes a per-run
  `pyproject.toml` into the run directory and bind-mounts it read-only over
  the baseline's one, so Flower and MatchFL runs use identical settings and
  the repository file is never modified. `iid` is rendered as the
  configured `iid_alpha`; `alpha=0` is rejected unless
  `partition.alpha_zero_substitute` is set explicitly.
- Clients are split over at most three servers (<= 30 each, globally unique
  `partition-id`s). The first server hosts superlink (+ rabbitmq/monitor for
  MatchFL, + toxiproxy/prometheus when the proxy is on) and publishes the
  ports other servers connect to. Secondary servers only run supernodes.
- With `--proxy`, a seeded share of clients connects through Toxiproxy
  (bandwidth + latency/jitter toxics); the rest connect directly.
  Toxiproxy byte counters are exported from Prometheus into `prometheus.csv`.
- Status is derived from the superlink log (`Run finished N round(s)`), not
  from container exit codes, because the existing commands always `exit 1`.

Each run writes `results/runs/<experiment>/<case>/<run-id>/` with
`config.yaml`, `compose/<server>.yaml`, `pyproject.toml`, `proxy/` (proxy),
`partitions.json`, `metrics.csv`, `matching.csv` (MatchFL), `prometheus.csv`
(proxy), `logs/` and `status.json`. Retries never overwrite earlier runs.

Known gaps to settle before the full campaign: a FedBN model for CIFAR-100
(`FedBNCNN` is 28x28-only, so `datasets.cifar100.model.fedbn` is `null`), the
paper's exact jitter value, and per-client RDF metadata if selection
experiments need ineligible clients (`matchfl.ineligible_metadata`).

### `experiments/analysis/gpu_usage/`

| File | Purpose |
| --- | --- |
| `check_gpu_util.py` | Reads an `nvidia-smi`-style CSV and displays GPU utilization, memory utilization, and VRAM use over time. When run directly, it expects `gpu_log.csv` in the current working directory. |
| `gpu_log.csv` | Example GPU telemetry input for the plotting script; it is collected during a run, not generated by `check_gpu_util.py`. |

### `experiments/analysis/message_overhead/`

| File | Purpose |
| --- | --- |
| `flower.csv` | Example Prometheus/Grafana CSV export for Flower traffic; input to the comparison utility. |
| `m4ml.csv` | Example Prometheus/Grafana CSV export for M4ML traffic; input to the comparison utility. |
| `message_overhead_util.py` | Cleans the two CSV inputs, normalizes units into MiB, and displays a time-series comparison. It reads the relative paths `./flower.csv` and `./m4ml.csv` when run directly. |

#### `experiments/analysis/message_overhead/prometheus/`

`graf.yaml` starts two Prometheus containers, each using a separate local
storage directory for M4ML and standard Flower metrics, plus Grafana. The
`prometheus_m4ml/` and `prometheus_standard/` subdirectories are Prometheus
time-series databases (including WAL/chunk files) created as the services
scrape and store data. Those database files are runtime-generated, not source
files.

### `experiments/analysis/plots/`

| File | Purpose |
| --- | --- |
| `create_diagramm.py` | Parses one or more training-metric CSVs, plots loss and accuracy by round/time, identifies a plateau/stalemate point, and saves the result as `comparison_plot.png` in the current working directory. It requires at least two valid input files. |
| `comparison_plot.png` | Generated example plot output from `create_diagramm.py`; omitted from the source-file inventory because it is generated. |
