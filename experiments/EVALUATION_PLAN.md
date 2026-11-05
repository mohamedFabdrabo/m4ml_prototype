# MatchFL Evaluation Runner: Simplified Implementation Plan

## Goal

Build a small Python runner that uses the repository's existing Docker and
Flower setup as its basis. The user supplies a complete experiment
configuration; the runner prepares the data partitions automatically,
generates the required Compose file(s), starts the run, captures the results,
and cleans up.

This is **not** a new deployment platform. Keep the implementation focused:

- One Python entry point.
- One configuration file per run, or one matrix configuration for a campaign.
- A small number of reusable Compose templates based on the existing files.
- Automatic dataset partitioning during experiment setup.
- One result directory per run.

Do not add a service framework, plugin system, elaborate orchestration layer,
or a separate mandatory command for partitioning. Use the existing
`deploy/compose` files and `deploy/flower/partition.py` as references and reuse
their behavior where suitable.

## Paper experiments and run count

For the complete paper evaluation, use the four executed federated-learning
groups below. Each condition compares **FedProx and FedBN**, each using
standard Flower and MatchFL. Start with one execution per condition and repeat
only failed or clearly invalid runs.

| Experiment | Cases | Runs |
|---|---|---:|
| Scalability and overhead | MNIST: 5, 10, 20, 50, 90 clients; CIFAR-100: 5, 10 clients | 7 dataset/client-count pairs × 2 algorithms × 2 systems = **28** |
| Discovery/selection with stragglers | MNIST/90 and CIFAR-100/10; straggler fractions 0.5 and 0.9 | 2 datasets × 2 algorithms × 2 systems × 2 fractions = **16** |
| Discovery/selection with non-IID data | MNIST/90 and CIFAR-100/10; Dirichlet α = 0, 0.1, 0.5, 1, 100 | 2 datasets × 2 algorithms × 2 systems × 5 α values = **40** |
| Discovery/selection with heterogeneous devices | Same two dataset/client settings; all five α values combined with straggler fractions 0.5 and 0.9 | 2 datasets × 2 algorithms × 2 systems × 5 α values × 2 fractions = **80** |
| **Total** | One run per condition | **164** |

The paper excerpt does not explicitly identify client counts for every
discovery/selection group. The counts above use the largest per-dataset
settings from the scalability experiment, consistent with the supplied
`experiments.yaml`; confirm that interpretation before the full campaign.
Also confirm exact jitter magnitude and any other settings not stated in the
paper. Do not silently invent paper parameters.

In the paper, “noise” refers to non-IID data heterogeneity (Dirichlet α), not
network noise. Keep data partitioning and network impairment as separate
settings. The paper discusses RDF-generation cost but does not require a
separate RDF-generation experiment in its evaluation.

## What to report

Capture and retain the following for every run:

- Per-round training loss and accuracy.
- Elapsed wall-clock time and number of completed rounds.
- Rounds-to-target-accuracy and time-to-target-accuracy, if a target is
  specified by the complete paper. Otherwise report the metric as unavailable
  rather than inventing a target.
- Run status and failure reason.
- For discovery/selection cases: expected eligible clients, selected clients,
  and whether selection/participation was correct.
- Prometheus/Toxiproxy time series for cases that use the proxy. The paper
  discusses transmitted-data metrics but says it does not report total bytes;
  treat byte totals as an additional measurement unless the paper authors
  direct otherwise.

## User inputs

The normal workflow should accept a single full configuration from YAML,
optionally overridden by command-line options. The user should not edit
generated Compose files.

Required or configurable values:

| Setting | Example values / purpose |
|---|---|
| Experiment | `scalability`, `stragglers`, `non_iid`, `heterogeneous`, or `all` |
| Dataset | `mnist` or `cifar100`; source path must point to the actual data |
| Client count | Total logical Flower clients |
| Algorithm | `fedprox` or `fedbn` |
| System | `flower` or `matchfl` |
| Partition | `iid` or `dirichlet`; alpha and random seed |
| Training | Rounds and algorithm parameters required by the existing Flower app |
| Stragglers | Enabled/disabled and fraction |
| Proxy/network | Proxy on/off; bandwidth, latency, jitter magnitude, affected-client fraction |
| Server deployment | Up to three server addresses/contexts; maximum 30 clients per server |
| Resources | Existing per-client CPU, memory, and GPU settings |
| Inputs for MatchFL | SPARQL query and client RDF metadata paths |
| Output | Results root and optional run name |

The runner should allow direct options such as:

```powershell
python experiments\run_experiments.py `
  --experiment scalability `
  --dataset mnist `
  --clients 50 `
  --algorithm fedprox `
  --system matchfl `
  --partition dirichlet `
  --alpha 0.5 `
  --seed 42 `
  --rounds 100
```

Proxy and straggler settings should be explicit when relevant, for example:

```powershell
python experiments\run_experiments.py `
  --experiment heterogeneous `
  --dataset mnist `
  --clients 90 `
  --algorithm fedbn `
  --system flower `
  --partition dirichlet `
  --alpha 0.1 `
  --proxy `
  --bandwidth-mbps 2 `
  --latency-ms 300 `
  --jitter-ms <confirmed-value> `
  --jitter-client-fraction 0.5 `
  --straggler-fraction 0.5
```

The exact CLI can be chosen during implementation. It must support both a
single run and expansion of the complete paper matrix. Reject invalid or
contradictory inputs before starting containers.

## Minimal implementation

### Python runner

Implement one main script, for example
`experiments/run_experiments.py`. Keep it understandable and use ordinary
functions rather than separate services or a large class hierarchy. Its
responsibilities are:

1. Read config and CLI overrides; print the resolved settings.
2. Expand one condition or the selected paper experiment into run cases.
3. Assign clients to servers (maximum 30 per server).
4. Create or reuse deterministic client partitions automatically.
5. Render one Compose file per participating server from the reusable
   template(s).
6. Start the deployment, wait for the training run to finish or time out, and
   collect logs and available metrics.
7. Stop only the Compose project created for that run.
8. Save status and artifacts under a unique result directory.

Useful optional flags are `--list` (show cases/counts without generating),
`--run` (start the generated Compose deployment; generation-only is the
default), `--run-name`, and `--timeout`. `--dry-run` may remain as a
generation-only compatibility alias.

### Compose templates

Use the existing Compose YAMLs as the source of truth for service commands,
images, volumes, resources, and networks. Keep only the minimum templates
needed for the distinct deployment topologies:

- Standard Flower topology.
- MatchFL topology, including monitor/broker components.
- Add Toxiproxy and Prometheus configuration only for experiment conditions
  that need network impairments or network measurements.

The Python runner fills in dataset paths, algorithm, client count, partition
IDs, server addresses, proxy settings, and output/log mounts. It writes the
rendered Compose YAML into that run's results folder. The runner must not
generate or maintain a hand-authored YAML for every matrix condition.

Client placement with the stated host limit:

| Clients | Client placement |
|---:|---|
| 5, 10, 20 | One server |
| 50 | Two servers, 25 clients each |
| 90 | Three servers, 30 clients each |

Use globally unique partition/client IDs across hosts. The servers need
reachable addresses and ports; Docker Compose networks do not automatically
span physical hosts. For every run, save the rendered Compose files so the
actual deployment can be inspected later.

### Automatic data partitioning

Partitioning happens inside the runner's setup before Compose starts:

1. Check that the selected dataset exists and matches the requested dataset.
2. Use the requested client count, IID/Dirichlet mode, α, and seed to create
   client partitions.
3. Save partitions in a deterministic cache directory keyed by dataset,
   client count, partition mode, α, and seed.
4. Reuse an existing partition set only when its saved settings match.
5. Make the same partition files available to paired Flower and MatchFL runs.
6. Save a small manifest with dataset, seed, α/mode, client IDs, and sample
   counts in the run output.

Adapt `deploy/flower/partition.py` where practical. Validate the paper's α=0
case with the installed partitioner; do not silently substitute another alpha
if it is unsupported. Verify CIFAR-100 availability rather than assuming
existing CIFAR-10 artifacts are equivalent.

### Network profiles and Prometheus

Reuse the repository's Toxiproxy/Prometheus containers and configuration
patterns where possible. The current timeout toxic is not a substitute for
the paper's bandwidth, latency, and jitter settings. The runner should
configure the requested profile, route the relevant traffic through the
proxy, and save the Prometheus export for that run. Use the same seeded
profile assignment for paired Flower and MatchFL conditions.

Only collect proxy/network metrics when configured. Training metrics come
from the Flower run/history/logging; Prometheus does not replace them. Store
the exact Prometheus export and query/units used in the run folder.

## Results layout

Create one directory per condition and attempt:

```text
results/runs/<experiment>/<condition>/<run-id>/
  config.yaml                 # resolved user inputs
  compose/
    server1.yaml
    server2.yaml              # only for multi-server runs
    server3.yaml              # only for three-server runs
  partitions.json             # seed and client sample counts
  metrics.csv                 # round, loss, accuracy, elapsed time
  matching.csv                # expected and selected clients, if applicable
  prometheus.csv              # only if proxy/Prometheus is enabled
  logs/
  status.json                 # completed / failed / timed out and reason
```

Never overwrite an earlier run. A retry gets a new run ID. Retain generated
Compose files and resolved settings alongside the measurements.

## Run workflow

For the default generation-only invocation, perform steps 1–5 and save the
generated files. With `--run`, execute this full sequence:

1. Parse and validate all user inputs.
2. Expand the selected experiment into cases, if matrix mode is requested.
3. Create or reuse the correct dataset partitions.
4. Assign client IDs to one, two, or three servers.
5. Render and validate the run's Compose YAML file(s).
6. Start required containers; configure and verify the proxy if enabled.
7. Run Flower training and capture training/matching/network metrics and logs.
8. Stop that run's containers and write final status/results.

Generation-only runs must not invoke Docker. If setup or partitioning fails,
do not launch Docker. Cleanup must be scoped to the current run and must not
remove datasets, cached partitions, or previous results.

## Implementation and execution estimate

The existing Compose files and partition helper should substantially reduce
work. The biggest risks are verifying the three-host network setup, providing
CIFAR-100 data/partition support, and collecting comparable metrics for both
Flower and MatchFL.

| Work | Estimate |
|---|---:|
| One Python runner with config/CLI handling and matrix expansion | 3–5 days |
| Automatic partition setup and validation | 2–4 days |
| Compose template rendering for existing Flower/MatchFL deployments | 3–6 days |
| Proxy/Prometheus wiring and metric/result saving | 3–6 days |
| End-to-end testing on one, two, and three servers | 3–5 days |
| **Implementation and validation total** | **About 3–5 weeks** |

The full matrix above is **164 training runs**, each executed once initially.
The repository has an example 100-round MNIST run of roughly 17 minutes, which
gives an optimistic sequential floor of about **47 hours**. Actual campaign
time will be longer due to setup/teardown, larger configurations, CIFAR-100,
server performance, and any reruns. Run a small pilot first and use its
measured case durations to update the schedule.
