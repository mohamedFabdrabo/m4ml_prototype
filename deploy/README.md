## `deploy/` — container and experiment deployment

Contains Docker build recipes, Docker Compose definitions, Flower setup code,
and files mounted into the containers.

### `deploy/part.sh`

Convenience entry point for `deploy/flower/partition.py`. It checks for a
Python 3 command and invokes the partition script in M4ML compose-generation
mode. It uses the existing CIFAR partition directories and writes
`deploy/compose/node-compose/node_standard.generated.yaml`. It does not create the
partitions itself.

### `deploy/compose/`

Docker Compose YAML files define the services, networks, volumes, resource
limits, and startup commands for experiment deployments.

Files directly in this directory:

| File | Purpose |
| --- | --- |
| `fedbn_node.yaml` | FedBN deployment using the node-oriented setup; includes the proxy/monitoring services configured in the file. |
| `fedbn_standard.yaml` | FedBN Flower deployment with its standard server/client setup. |
| `fedrep_standard.yaml` | Standard Flower deployment for the FedRep baseline. |
| `flower_standard.yaml` | Standard Flower deployment, without the M4ML-generated node topology. |
| `flower_standard.generated.yaml` | Generated Flower-only CIFAR deployment with a SuperLink and one SuperNode per existing data partition. |
| `flower-compose/flower_fedprox_noise.yaml` | Hand-maintained Flower-only FedProx run with pass-through Toxiproxy and Flower-proxy metrics. |
| `flower-compose/flower_fedavg_noise.yaml` | Matching Flower-only FedAvg comparison run with the same proxy and metrics setup. |
| `moon_standard.yaml` | Compose definition for the MOON experiment, including its server and replicated client service. |
| `node_standard.yaml` | Standard M4ML node deployment definition. |
| `node_test.yaml` | Test-oriented node deployment definition. |
| `node-compose/node_standard.generated.yaml` | Generated M4ML Compose file. `deploy/part.sh` invokes `deploy/flower/partition.py` to write it from the existing partition count; it is generated output, not a hand-maintained template. |

The M4ML SuperLink services in `node_standard.yaml` and
`node-compose/node_standard.generated.yaml` persist Flower logs under
`deploy/compose/logs/`. `training.log` contains run lifecycle events, rounds,
and metrics; `flower-runtime.log` retains the full Flower subprocess output.
Both files append across runs and are excluded from Git. To follow the concise
training log from PowerShell, run
`Get-Content .\deploy\compose\logs\training.log -Tail 60 -Wait`.

The Flower-only comparison Compose files are maintained directly and should
not be regenerated with `deploy/flower/partition.py`. Both route their
SuperNodes through the same unimpeded Toxiproxy hop (`toxiproxy:9092` to
`superlink:9092`) and scrape only the `flower-proxy` series from Toxiproxy.
Prometheus remains available on `localhost:9090` whether or not a toxic profile
is selected. The `toxiproxy_side_car` loads every `*.json` file in the selected
profile directory; the default profile for these Flower files is `none`.
Select another directory without editing Compose, for example:

```bash
TOXICS_PROFILE_DIR=../../resources/toxic_extra \
  docker compose -f deploy/compose/flower-compose/flower_fedavg_noise.yaml up
```

Paths in `TOXICS_PROFILE_DIR` are resolved relative to the Compose file. Put
one Toxiproxy toxic JSON object per file in the directory. Use
`deploy/resources/toxic_profiles/none` to keep the proxy and its Prometheus
traffic metrics but apply no impairment. The generated M4ML Compose file
defaults to `deploy/resources/toxic_profiles/default`; the same environment
variable can select a different profile there.

The mounted `proxies.json` passed to Toxiproxy's `-config` option defines proxy
listeners and upstreams. Toxic JSON files are not that startup config: the
sidecar posts them to the Toxiproxy API after startup.
They use the same service names as the M4ML node Compose file and emit the
completion marker expected by `run_compose.py`. FedProx uses a client-side
proximal term with `mu=1.0`; FedAvg uses `mu=0.0`. Both use the shared number
of server rounds in `quickstart-docker/pyproject.toml`. The image requires
NVIDIA GPU support because the quickstart-docker training handler exits when
CUDA is unavailable. The Flower Compose files reuse `node:v2.0`; build it
once with `docker compose -f
deploy/compose/node-compose/node_standard.generated.yaml build monitor` if it
is not available locally.

Run either comparison with:

```bash
sudo -E python3 experiments/run_compose.py \
  --compose-file deploy/compose/flower-compose/flower_fedprox_noise.yaml
sudo -E python3 experiments/run_compose.py \
  --compose-file deploy/compose/flower-compose/flower_fedavg_noise.yaml
```

These M4ML SuperLink services also set
`FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1`. The Flower app's pinned
dependencies are preinstalled in the `node:v2.0` image so each run does not
spend its task lifetime creating a fresh environment with `uv sync`. Rebuild
the shared image and recreate the services after changing these dependencies:
`docker compose -f deploy\compose\node-compose\node_standard.generated.yaml up -d --build --force-recreate`.

#### Local scalability comparisons

`scalability/flower/` contains native Flower counterparts to the five
`scalability/m4ml/` cases: `minst_5`, `minst_10`, `minst_20`,
`cifar100_5`, and `cifar100_10`. They use the same image, Flower app,
dataset mounts, model dimensions, client counts, CPU/memory limits, and GPU
reservations as their corresponding M4ML files.

The default toxic profile and `TOXICS_PROFILE_DIR` selection are identical to
the M4ML files. The sidecar applies the same toxic JSON to `flower-proxy`
instead of `rabbitmq-proxy`; SuperNodes connect through Toxiproxy to Flower's
Fleet API. This preserves the configured impairment, not identical network
behavior: the baseline impairs Flower gRPC rather than middleware AMQP traffic.
Prometheus, RabbitMQ and the middleware monitor and processes are intentionally
absent from the Flower scalability files.

The separate `scalability/flower/minst_90.yaml` is a Swarm comparison for
the direct 90-client M4ML stack. It uses direct Flower connections without
Toxiproxy and preserves the 90-client datasets, node placements, and per-client
limits. Run it with `experiments/run_swarm.py` as documented in
[`experiments/README.md`](../experiments/README.md).

For example, from the repository root:

```bash
sudo -E python3 experiments/run_compose.py \
  --compose-file deploy/compose/scalability/flower/minst_5.yaml
```

The files require the referenced dataset partitions and NVIDIA GPU support.
They use fixed container names; run comparisons sequentially, not
simultaneously. The runner checks Flower's logs for completed rounds, since the CLI exit code
alone is not proof of a completed training run. See
[`experiments/README.md`](../experiments/README.md) for traffic measurement
scope and limitations.

For the paired proxy and direct filenames, seed settings, registration minimum,
and monitoring limitations, see
[`experiments/README.md`](../experiments/README.md#paired-proxy-variants).

#### CIFAR-100 dynamic selection experiment

`scalability/m4ml/cifar100_10_selection.yaml` uses the separate
`benchmarks/baselines/m4ml_selection` Flower app and the existing ten CIFAR-100
partitions. It does not change `lib/`, `app/`, or the quickstart baseline.
The middleware's existing query admits all ten nodes; a new Flower strategy
executes `resources/cifar100/selection_query.rq` on its own RDF graph, not in
the middleware monitor.

The server reads the mounted training partitions to build an in-memory graph of
actual fine-class sample counts. This centralized access is an
experiment assumption, not a privacy-preserving deployment. Each partition is
split reproducibly by class: roughly 10% is reserved for validation, with at
least one training example retained for each present class. Both RDF and random
modes use this same split. The existing test partitions remain separate from
selection and are used for reported global test accuracy.

Before each round the strategy obtains each node's partition fingerprint. In
round one, SPARQL retrieves the fine-class counts and Python checks all 120
seven-client combinations, choosing the one with the smallest total-variation
distance from the full training distribution. Ties use fingerprint order.
The untrained model's validation errors do not affect this initial choice.

After each round, the server evaluates the global model on the held-out
validation split and records the error rate of every fine class. From round
two, SPARQL greedily selects seven clients, updating coverage after each choice.
For class `j`, its weight is `1 + validation_error[j]`, and a client's
contribution is its share of that class's training samples, discounted by
`1 +` the class share already selected in the current round. The sum of
these contributions is divided by `1 + completed_participations / (round - 1)`.
This soft penalty discourages repeated selection but does not force rotation.
FedAvg still weights model updates by client sample count. Participation counts
advance only after successful aggregation. The selected fingerprints, Flower
node IDs, initial distribution distance, and validation errors are logged.

The initial optimization guarantees only the closest class histogram among the
available combinations, not the best first-round accuracy. Later selection is
a heuristic and does not guarantee an accuracy advantage or improvement in
every round. Exact class counts reveal label distributions; no privacy
protection is provided.
Each run also saves its initial RDF graph and final model under a uniquely
named directory in `deploy/compose/logs/selection_runs/`; its path is logged.

Build the existing `node:v2.0` base first if needed, then build the dedicated
server image (which adds RDFLib):

```bash
docker compose -f deploy/compose/scalability/m4ml/cifar100_10_selection.yaml build monitor
docker compose -f deploy/compose/scalability/m4ml/cifar100_10_selection.yaml build superlink
```

Run the two modes sequentially with the same seed and hardware:

```bash
M4ML_SELECTION_MODE=rdf python3 experiments/run_compose.py \
  -f deploy/compose/scalability/m4ml/cifar100_10_selection.yaml \
  -o results/runs/selection/rdf
M4ML_SELECTION_MODE=random python3 experiments/run_compose.py \
  -f deploy/compose/scalability/m4ml/cifar100_10_selection.yaml \
  -o results/runs/selection/random
```

For a direct Flower FedAvg baseline with random selection and no M4ML
middleware, use the corresponding selection-benchmark Compose file:

```bash
python3 experiments/run_compose.py \
  -f deploy/compose/scalability/flower/cifar100_10_selection.yaml \
  -o results/runs/client_selection/flower/cifar100_10
```

This direct baseline extends `flower/cifar100_10_no_proxy.yaml`, uses the
same selection app, data splits and configured training settings, and forces
`M4ML_SELECTION_MODE=random` and `M4ML_ALGORITHM=FedAvg`. The app still builds
the RDF graph and computes validation metrics in random mode, but does not use
SPARQL to select clients. The Compose files share a fixed `superlink` container
name and must not run simultaneously. The benchmark and datasets are mounted,
not snapshotted, so verify they have not changed when comparing saved runs.

Use `sudo -E` if needed for Docker access. The runner removes containers for
the selected Compose project; do not run it while that project is in use.
Fixed container names also require sequential execution. Both modes use
FedAvg, 50 rounds and seven training clients per round with the current
configuration, but the RDF mode incurs
identity-query and SPARQL overhead. Check completed rounds and client failures,
compare `global_eval_acc` across multiple paired seeds, and report client
sample counts as well as accuracy. Existing scalability results use the full
training partitions, so they are not a matched baseline for this split.
To repeat with another seed, change `seed` in the selection app's
`pyproject.toml` and run both modes with that same value. Node registration
order and GPU execution can still vary. Do not tune the selection heuristic
using the reported test accuracy. Although test accuracy is logged each round
for monitoring, use held-out validation metrics to choose hyperparameters,
checkpoints, and selection variants before reporting final test results.

#### Measuring discovery and selection overhead

Rebuild the mounted Java application with `gradle :app:installDist` before
collecting new runs. The runner saves each service's output under the run's
`logs/` directory. Search for `[M4ML_TIMING]`: Java records monotonic elapsed
wall time in `duration_ns`; the shared Python quickstart uses the same unit,
while the separate CIFAR-100 selection app uses `duration_s`. Timings are not
CPU time and include scheduling or contention. Java logs describe completed
operations; Python phase timings also record `outcome=error` when an operation
raises.

* Supernodes log RDF file loading, identifier insertion, Turtle serialization,
  and forwarded query parsing. The scalability Compose files load an existing
  Turtle file: `rdf_load` is **not** the cost of generating that file.
* The SuperLink logs discovery query loading and serialization. The monitor
  logs incoming RDF parsing, named-graph insertion, query parsing and
  serialization, and `sparql_select` on either the union graph or one client
  graph. A union query can return multiple clients; later arrivals are checked
  individually. Query timings include consuming the result set.
* Discovery `broker_publish_confirm` includes the publish, confirmation,
  retries and waiting; it is not pure network transit. Correlate existing
  `PUBLISH` and `RECEIVE` events using their message IDs and container
  timestamps to estimate delivery intervals. Flower request/response events can
  likewise be paired by correlation ID, but their round trips include broker,
  queueing and application processing. Docker timestamps require synchronized
  host clocks for cross-host comparisons.
* The shared quickstart app logs per-round `configure_train`,
  `train_roundtrip`, and `aggregate_train` durations in `superlink.log`.
  `train_roundtrip` includes delivery, client task execution, and waiting for
  replies. Supernodes log `local_fit` and the broader `train_task` duration;
  the latter also includes model/data setup and reply construction. Evaluation
  has corresponding `evaluate_roundtrip`, `local_evaluate`, and
  `evaluate_task` events, while the SuperLink logs `global_evaluate`.
  Match events by round and client ID. Client work overlaps the server
  round-trip, so do not sum those durations as exclusive wall-clock time.
* The separate CIFAR-100 selection app logs partition loading/splitting, RDF
  graph construction and saving, validation, per-round client identity
  round trips, seven SPARQL queries combined, and the total selection call.
  `selection_total` includes query time; do not add them together. Identity
  round trips and validation are not SPARQL time. Python output can be
  buffered, so use the recorded durations and round numbers, not Docker
  timestamps, for these measurements. Random mode also builds and saves the
  graph and runs validation, so it does not eliminate these shared costs.

Network byte counters in `network_summary.json` are sampled per-container
interface totals, not latency or unique network traffic; forwarded bytes appear
at multiple hops and the last sample may miss later traffic. Compare completed,
matched runs with the same data, training configuration and hardware; report
timing distributions, startup versus per-round costs, and repeated-run
variation. Instrumentation itself adds overhead. Existing runs cannot acquire
these new operation timings retroactively.

#### Provisional MNIST/10-client follow-up experiments

`other-experiments/m4ml/` and `other-experiments/flower/` contain matching
MNIST/10-client Compose files based on the scalability workloads under separate
Compose project names. Each file mounts its profile directory directly; no
profile environment variable is needed. They use the existing
`datasets/mnist-partitions/10clients` data; its alpha and seed are not set or
verified by these files. Changing alpha requires separately prepared
partitions and matching dataset mounts for both systems. Do not overwrite
existing partitions or infer their alpha from a directory name.

Four provisional profile directories each contain one unchanged numbered
toxic from `resources/toxic_extra/`:

| Compose file in each system directory | Profile directory | Existing source | Settings |
| --- | --- | --- | --- |
| `minst_10_latency_downstream.yaml` | `provisional-latency-downstream` | `toxic1.json` | downstream latency 200 ms, jitter 150 ms, toxicity 0.8 |
| `minst_10_timeout_downstream.yaml` | `provisional-timeout-downstream` | `toxic2.json` | downstream timeout 0 ms, toxicity 0.15 |
| `minst_10_latency_upstream.yaml` | `provisional-latency-upstream` | `toxic3.json` | upstream latency 200 ms, jitter 150 ms, toxicity 0.8 |
| `minst_10_reset_downstream.yaml` | `provisional-reset-downstream` | `toxic4.json` | downstream reset after 600000 ms, toxicity 0.85 |

`minst_10.yaml` in each directory continues to use the existing `default`
timeout profile.

These are individual existing toxics, not confirmed paper profiles and not
four stages of an experiment. A zero timeout drops data until the toxic is
removed rather than closing the connection, so that profile may stall a run.
Toxicity is a per-link probability, not a fixed fraction of straggler clients.
All client connections through the selected proxy are eligible for the toxic;
no client-specific straggler selection or computation slowdown is configured.
The middleware profile affects AMQP while the native Flower profile affects
gRPC, so identical toxic parameters do not imply identical network behavior.
Confirm the paper's intended settings before using these as reported results.

Choose the Compose file for the profile you want:

```bash
sudo -E python3 experiments/run_compose.py \
  -f deploy/compose/other-experiments/flower/minst_10_latency_downstream.yaml \
  -o results/runs/other-experiments/flower
```

Replace `flower` with `m4ml` for the corresponding middleware run and use the
same profile and partitions. Run
sequentially: the scenarios retain fixed container names and the Prometheus
port. The runner captures Compose configuration but not profile contents or
partition metadata, so record the actual toxic JSON and alpha/seed separately
for every run.

The attached paper's evaluation section (sections 4.1-4.2, PDF page 7)
describes the three follow-up settings as stragglers (proxy enabled), non-IID
data ("noise"), and heterogeneous devices (proxy and non-IID data together).
It lists alpha values 0, 0.1, 0.5, 1, and 100; transmission rates 2 and
10 Mb/s; latencies varying from 200 to 400 ms across clients; jitter for 50%
of clients; and FedProx straggler fractions 0.5 and 0.9 for dropout emulation.
It does not specify the jitter magnitude or how clients are assigned individual
network conditions. In particular, alpha 0 is not a valid positive Dirichlet
concentration; clarify how the paper intends that limiting case to be generated.

`resources/toxic_profiles/noise-fixed/` is a fixed, bidirectional approximation
for network experiments: it applies 300 ms latency with 50 ms jitter and
250 KB/s bandwidth (2 Mb/s) in both directions. Each toxic has toxicity 0.5.
Set `TOXICS_PROFILE_DIR` to this directory to use it. Toxiproxy's toxicity is
probabilistic and does not guarantee that exactly half of clients are impaired.
These choices do not reproduce the paper's client-specific latency or jitter
assignment. Flower proxies gRPC, while M4ML proxies RabbitMQ, so the resulting
network effects are not directly equivalent. The four provisional toxics above
are also exploratory profiles, not paper reproductions.

The paper specifies 90 MNIST and 10 CIFAR-100 clients for its follow-up
experiments and compares FedProx and FedBN. These user-requested MNIST
10-client scenarios currently run the shared default FedAvg workload, use the
existing partitions, and do not implement FedProx/FedBN comparisons or
client-specific straggler assignment. They are exploratory, not paper
reproductions.

#### Multi-node MNIST scalability stacks

`scalability/m4ml/minst_60.yaml` and `minst_90.yaml` are Docker Swarm stack
files for one MNIST SuperLink on the manager and 60 or 90 SuperNodes on GPU
workers. Validate and deploy from the repository root on the Swarm manager:

```bash
docker stack config -c deploy/compose/scalability/m4ml/minst_60.yaml
docker stack deploy --resolve-image never \
  -c deploy/compose/scalability/m4ml/minst_60.yaml minst
```

Use `minst_90.yaml` for the 90-client run. Deploying either file under the
same stack name updates that stack. Check progress with `docker service ls`
and `docker service ps minst_super_node_0`.

Before deploying, ensure the GPU worker nodes have the `gpu=true` node label,
the NVIDIA Container Toolkit is configured and NVIDIA is Docker's default
runtime on those workers, and `nvidia-smi` works inside a test container.
The stack files set `NVIDIA_VISIBLE_DEVICES=all`; Swarm's stack format does
not support the Compose GPU device reservation or per-service runtime
fields, so GPU access must be configured on each worker's Docker daemon.
This makes all GPUs on an assigned worker visible to each client task; it
does not reserve or isolate one GPU per task.

Swarm does not build images or distribute bind-mounted files. Make
`m4ml-node:v2.0` available on every worker and on the manager, and
`rabbit_plug:management` on the manager. The stack bind-mounts the app build,
MNIST partitions, model, and configuration from the host. Those paths must
exist on every node where the services using them can run; use shared storage
mounted at the same path or put the repository, app build, and data at the
same absolute path on all participating machines. The 60-client MNIST
partition directory is not currently present in this checkout. Generate it
with the intended split settings before deployment, for example:

```bash
read -r -p "Alpha used for the MNIST split: " MNIST_ALPHA
python3 deploy/flower/partition.py --partition --dataset mnist --clients 60 \
  --alpha "$MNIST_ALPHA" --output-dir datasets/mnist-partitions/60clients
```

For directly comparable 60- and 90-client runs, use the same partitioning
alpha and seed. The 90-client partition directory is already referenced by
the 90-client stack.

The stack files intentionally omit Compose `depends_on` and `build`, which
Swarm does not apply during stack deployment. Services may start concurrently;
in particular, verify Toxiproxy toxic-profile loading before collecting
measurements. Scalability stacks do not deploy Prometheus. Do not deploy until the administrator approves
the required inter-node Swarm traffic and GPU runtime configuration.

#### `deploy/compose/cifar/`

Contains eight FedProx Compose variants for CIFAR: `fedprox_node.yaml`,
`fedprox_node10.yaml`, `fedprox_node20.yaml`, `fedprox_node30.yaml`,
`fedprox_standard.yaml`, `fedprox_standard10.yaml`,
`fedprox_standard20.yaml`, and `fedprox_standard30.yaml`. The `node` and
`standard` names distinguish the deployment layouts; the numbered variants
are alternate configurations of those layouts. Each file starts the Flower
services and mounts the required baseline and data resources.

#### `deploy/compose/mnist/`

Contains twelve FedProx Compose variants for MNIST:
`fedprox_node.yaml`, `fedprox_node10.yaml`, `fedprox_node20.yaml`,
`fedprox_node30.yaml`, `fedprox_node_master.yaml`,
`fedprox_node_slave.yaml`, `fedprox_standard.yaml`,
`fedprox_standard10.yaml`, `fedprox_standard20.yaml`,
`fedprox_standard30.yaml`, `fedprox_standard_master.yaml`, and
`fedprox_standard_slave.yaml`. They provide node-oriented and standard
deployments, including numbered and master/slave variants, with the MNIST
dataset and FedProx baseline mounted into the containers.

### `deploy/docker/`

Docker build recipes create the container images used by the Compose files.

| File | Purpose |
| --- | --- |
| `Dockerfile_fedbn` | Installs the runtime and dependencies for Flower's FedBN baseline. |
| `Dockerfile_fedprox` | Installs the runtime and dependencies for Flower's FedProx baseline. |
| `Dockerfile_fedrep` | Installs the runtime and dependencies for Flower's FedRep baseline. |
| `Dockerfile_moon` | Installs the runtime and dependencies for Flower's MOON baseline. |
| `Dockerfile_node_pytorch_mon` | Builds the Python/Java runtime image for the M4ML node and monitoring services, including Flower/PyTorch dependencies. |
| `Dockerfile_rabbit` | Extends RabbitMQ's management image and enables the event-exchange and Prometheus plugins. |
| `pyproject.toml` | Python project/dependency and tool configuration used when building or working with the deployment-side Python environment. |

### `deploy/flower/`

Holds the Flower setup script and its configuration, plus CIFAR partition data
mounted by generated or hand-authored Compose deployments.

| File | Purpose |
| --- | --- |
| `config.toml` | Flower remote-deployment configuration, including the server address and insecure connection setting. |
| `partition.py` | Partitions dataset splits, reports/plots partition label distributions, and generates Flower or M4ML Compose YAML. Its `--partition` and `--splits` modes create data partitions; `--flower` and `--m4ml` modes generate Compose files. |

To partition CIFAR-100 or MNIST with the same Dirichlet alpha for train and
test, run `partition.py --partition --dataset <cifar100|mnist> --clients N
--alpha A --output-dir PATH`. If `--data-path` is omitted, the script downloads
the dataset from Hugging Face; otherwise, it accepts a local NPZ in the
existing `cifar10_complete.npz` schema, a saved Hugging Face dataset directory,
or a torchvision dataset root. For example:

```bash
python deploy/flower/partition.py --partition --dataset mnist \
  --clients 10 --alpha 0.5 --output-dir ./mnist-partitions
```

Partitions are written under `PATH/data/train/partition_N` and
`PATH/data/test/partition_N`, with distribution reports alongside them.
In the generated node Compose setup, the SuperLink mounts the complete
`data/test` directory for evaluation; the quickstart server combines its
`partition_N` datasets, while each SuperNode continues to mount only its own
test partition.

#### `deploy/flower/cifar-10-batches-py/data/`

Contains separate `train/` and `test/` partition trees. Each has
`partition_0` through `partition_9`, containing partition dataset data and
Hugging Face dataset metadata/state files. `partition.py` creates these
artifacts when run in data-partitioning mode. The `dist_train.txt`,
`dist_test.txt`, `dist_train.png`, and `dist_test.png` files record or
visualize the corresponding partition label distributions and are produced
by the partitioning/analysis code. These are generated data and are therefore
not individually catalogued here.

### `deploy/resources/`

Configuration and test data mounted into deployments:

| File | Purpose |
| --- | --- |
| `example_query.rq` | Legacy CIFAR-10-shaped SPARQL example; scalability configs use dataset-specific queries below. |
| `prometheus.yml` | Legacy Prometheus scrape configuration for existing deployments. |
| `prometheus_flower.yml` | Flower-only scrape configuration, retaining only Flower-proxy metrics. |
| `prometheus_rabbitmq.yml` | Reusable RabbitMQ-only Prometheus scrape configuration. |
| `flower_proxy.json` | Toxiproxy pass-through proxy definition for the Flower SuperLink channel. |
| `proxies.json` | Toxiproxy proxy definitions, including the RabbitMQ and Flower traffic paths. |
| `test.ttl` | Legacy CIFAR-10-shaped RDF example; scalability configs use dataset-specific metadata below. |
| `toxics.json` | Legacy Toxiproxy fault-injection definition used by older Compose configurations. |

The scalability M4ML deployments use dataset-specific matching resources:
`resources/cifar100/{test.ttl,example_query.rq}` and
`resources/mnist/{test.ttl,example_query.rq}`. The metadata describes the
partition's image shape and label field; it deliberately omits sample counts
because partition sizes vary. Each client is assigned its own identifier when
it advertises the metadata, and the matching query returns that identifier only
when the metadata describes the configured dataset. Older Compose files may
still mount the legacy top-level resources.

#### `deploy/resources/toxic_extra/`

Contains eight optional Toxiproxy fault profiles: `bandwidth.json`,
`latency_d.json`, `latency_u.json`, `reset.json`, and `toxic1.json` through
`toxic4.json`. They describe alternate bandwidth, latency, timeout, and
connection-reset behaviors. They are reference configurations; a deployment
uses them only when selected/mounted in place of its active toxic definition.
