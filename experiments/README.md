## `experiments/` — running existing Compose experiments

Use the single Python runner from the repository root:

```bash
python3 experiments/run_compose.py --compose-file deploy/compose/scalability/m4ml/minst_5.yaml
python3 experiments/run_compose.py --compose-file deploy/compose/scalability/flower/minst_5.yaml
```

Use `sudo -E python3` if Docker requires elevated access. Docker Compose and
a locally accessible Docker Engine Unix socket are required. The selected
Compose file must define a `superlink` service that logs
`Flower run CLI exited with code N`. The runner does not modify the Compose
file. Without `--compose-file`, it uses the node-standard generated file.

The runner validates the configuration, removes existing containers and
orphans from the selected Compose project, starts it, collects results and
then removes its containers. **Do not run it against a project that is
already in use.** It does not remove named volumes or images. Run the
comparison files sequentially because they use fixed container names and ports.
When the Python runner is started with `sudo`, its Docker commands inherit
those privileges; they do not need a separate `sudo`. The runner prints a
progress update approximately every 30 seconds. The last logged round may lag
behind actual training because Flower output can be buffered.

`--timeout-seconds` sets the overall startup and run wait (default: four hours,
or `RUN_TIMEOUT_SECONDS`); `--sample-interval-seconds` sets the delay between network sampling sweeps
(default: one second; each sweep takes additional time). On timeout, failure or interruption,
the runner attempts to collect partial results and clean up. Output is written
to a fresh `results/runs/manual/<run-id>/` directory; when invoked with sudo,
ownership is returned to the invoking user.

Choose a different parent directory with `--output-dir` (or `-o`):

```bash
sudo -E python3 experiments/run_compose.py \
  -f deploy/compose/scalability/flower/minst_5.yaml \
  --output-dir results/runs/scalability/flower
```

Each run gets a new timestamped subdirectory inside the selected directory;
existing runs are not overwritten. Relative paths are resolved from the
repository root; absolute paths and `~` are also supported. The runner creates
the parent directory if necessary and prints the final run directory.

### Results and limitations

The same files and measurement method are used for both M4ML and Flower:

- `compose.yaml` and `compose.config.yaml`: input and resolved configurations.
- `logs/`: container status and logs for every Compose service.
- `metrics.csv`: round-level training and evaluation values parsed from Flower.
  `eval_loss` and `eval_acc` are aggregated client evaluation; the
  `global_eval_*` columns are server-side evaluation when logged; at round 0
  the initial global result is also reported in `eval_loss` and `eval_acc`.
  `elapsed_s` is intentionally empty: Docker timestamps can reflect buffered
  log delivery rather than when a round happened.
- `training_summary.json`: algorithm, proximal coefficient, configured and
  verified completed rounds, CLI exit code, CLI start-to-exit elapsed time and
  the ServerApp's strategy elapsed time and reported exceptions when logged.
  CLI elapsed time includes
  startup and is not per-round training time.
- `network_stats.csv`: time-stamped raw Docker Engine receive/transmit byte
  counters sampled for SuperLink, SuperNodes, Toxiproxy, RabbitMQ and monitor
  when present.
- `network_summary.json`: the last observed counters per container, sample age,
  missing services, counter resets and sampling errors. These counters include
  control and monitoring traffic. A message forwarded through multiple
  containers is counted at each hop; **do not sum them as unique traffic**.
  They are cumulative from container creation and are lower bounds at the end
  of the run: traffic after the final sample, particularly when a container
  exits before collection, cannot be recovered. They can also include startup
  and post-training traffic before the final sample. Compare equivalent container
  roles and inspect sample ages, topology and noise before drawing conclusions.
- `status.json`: completion and collection status. Missing counters or sampling
  errors produce a partial status; a sampled counter is not an exact final
  count.

Historical results created by `run_and_collect.sh` are not modified. Their
Prometheus proxy counters and Docker network totals use different scopes and
must not be compared directly. Missing historical container samples and
buffered per-round timestamps cannot be reconstructed; rerun the experiments
to obtain the new measurements.

### Paired proxy variants

The table identifies the proxy-enabled and direct file for each system; paths are relative to
`deploy/compose/scalability/` and use the `.yaml` extension.

| Cases | Flower with proxy | Flower direct | MatchFL with proxy | MatchFL direct |
|---|---|---|---|---|
| `minst_5`, `minst_10`, `minst_20`, `cifar100_5`, `cifar100_10` | `flower/<case>` | `flower/<case>_no_proxy` | `m4ml/<case>` | `m4ml/<case>_no_proxy` |
| `minst_50` | `flower/minst_50_with_proxy` | `flower/minst_50_no_proxy` | `m4ml/minst_50` | `m4ml/minst_50_no_proxy` |
| `minst_90` | `flower/minst_90_with_proxy` | `flower/minst_90` | `m4ml/minst_90` | `m4ml/minst_90_no_proxy` |

Use the aligned Flower 50-client files in the table: unlike the original
`flower/minst_50.yaml`, they place client 19 on mon6, matching MatchFL
(19 clients on mon5 and 31 on mon6).

Proxy-enabled cases use the same `TOXICS_PROFILE_DIR` profile, but Flower
proxies gRPC and MatchFL proxies RabbitMQ AMQP. The same toxic settings
therefore do not guarantee equivalent network effects. The default profile
injects an upstream timeout; set `TOXICS_PROFILE_DIR` to the absolute path of
`deploy/resources/toxic_profiles/none` for pass-through. Scalability variants
do not deploy Prometheus; the runners do not collect its time series. Reusable
scrape configurations remain under `deploy/resources/`. MatchFL still requires
RabbitMQ without Toxiproxy.

Use `run_compose.py` for the five smaller local cases and `run_swarm.py` for
the 50- and 90-client Swarm cases. All comparisons should use the same
Flower run settings and be run sequentially on equivalent hardware.

All paired cases wait for their configured client count before sampling;
each client container has a 2 GB memory limit. The shared Flower app sets
`seed = 42` in `benchmarks/baselines/quickstart-docker/pyproject.toml`.
It seeds server model initialization and Python sampling, and derives
client/round-specific shuffle seeds from the saved training partition
fingerprints. Use the same seed and identical partitions for each paired
comparison; for independent repeats, vary the seed between pairs. New runners
record the logged seed in `training_summary.json` when available. This does
not guarantee identical selected partitions or bitwise results: Flower node
IDs/order, client availability, GPU operations, and message timing may vary.
Evaluation still covers all available clients in sequential batches, subject
to failures.

### Swarm experiments

`run_swarm.py` is a separate runner for Swarm stack files. It does not modify
or invoke `run_compose.py` to start or stop services. Run it on a Swarm
manager, supplying every node that can run a task from the stack:

```bash
sudo -E python3 experiments/run_swarm.py \
  --compose-file deploy/compose/scalability/m4ml/minst_50.yaml \
  --nodes mon5 mon6 \
  --output-dir results/runs/scalability/m4ml
```

For the native Flower comparison to the direct 90-client MatchFL stack:

```bash
sudo -E python3 experiments/run_swarm.py \
  -f deploy/compose/scalability/flower/minst_90.yaml \
  --stack-name flower90 \
  --nodes mon5 mon6 mon3.lab.cs.uni-potsdam.de \
  -o results/runs/scalability/flower/minst90 \
  --summary-only
```

This Flower stack uses the same app, 90-client dataset, client GPU/CPU/memory
limits and node placements as the direct MatchFL stack. Its SuperNodes connect
directly to SuperLink; it has no MatchFL, RabbitMQ, monitor or Toxiproxy.
Use the same Flower run configuration for both experiments. Network counters
cover different service topologies and should be compared by role, not as
identical traffic paths.

By default the stack name is `minst`; use `--stack-name` to choose another.
The runner refuses to replace an existing stack with that name. Stop the
existing stack yourself before running this command if you intend to reuse
the name. The runner creates and removes its own stack and temporary
samplers, but does not remove stack volumes or images. Run only one
experiment using the same datasets, logs, and hardware at a time.

The stack's images and bind mounts must already exist on their eligible
nodes, and GPU access must work from Swarm tasks on the hosts that run
clients. The sampler uses the local `node:v2.0` image on each listed node;
`--sampler-image` selects another locally available Python 3 image. Sampler
services are pinned to the named Ready, Active nodes, and never request GPU
access. **Each sampler mounts the node's Docker socket. This grants
root-equivalent control of that host even though the mount is read-only.**
Use only with authorization and only list the participating hosts.

When a `toxiproxy_side_car` is present, the runner first deploys the
infrastructure with the monitor, SuperLink, and clients scaled to zero. It
waits for the sidecar to complete before starting them. The file is not
modified. Swarm can still start Flower before all clients have registered;
the runner checks Flower's `configure_train` availability messages for every
configured round and marks the result partial if the expected number of
client services was not available. It also marks client training failures,
missing samples, unsampled nodes, and collection errors as partial. It does
not change the Flower sampling fraction or guarantee all clients train in
every round. Client, monitor, and SuperLink services must each have one
replicated task, including when no sidecar is present.

Temporary Flower log polling failures are reported and retried until the
overall timeout. During collection, a failed or timed-out service log does
not prevent other logs and samples from being saved. Any partial output
received before a timeout is retained, and the result is marked partial.
The runner collects SuperLink and sampler logs before client logs and writes
a partial status immediately in case collection is interrupted. Failed
client replies reported by Flower aggregation also mark the result partial,
even if the Flower CLI finishes successfully. These checks do not determine
why Docker or a client failed, or recover output never received.

Pass `--summary-only` to skip collecting client and other non-SuperLink
service logs. The runner still collects SuperLink and sampler logs, stack task
status, metrics, and network samples to produce the usual summaries. This
avoids waiting for each client log, but client failures visible only in those
logs cannot be detected; `status.json` records the service log scope. The
default remains collection of all service logs. This option only changes
post-run log collection: it does not disable samplers, prevent host OOM, or
make incomplete runs valid. Flower aggregation failures and incomplete
network samples still produce partial status and a nonzero exit.

The quickstart ServerApp optionally accepts `M4ML_MIN_AVAILABLE_NODES` in the
SuperLink environment. When set, Flower waits for that many registered nodes
before sampling; if they do not register, the runner can time out. The
50-client M4ML stack sets it to 50. Other stacks retain Flower's default
unless they explicitly set it. With the option set, the minimum training
sample is the configured fraction of that count, and the minimum evaluation
sample is the full count.

The quickstart app uses `batch_size` from its Flower run configuration for
client training, client evaluation, and server-side evaluation. Changing it
changes training and timing; use the same value across comparison runs.

`evaluation_batch_fraction` in the quickstart Flower configuration limits
each concurrent group of client evaluations. For example, `0.20` evaluates
90 available clients in groups of 18, one group after another. All selected
clients are scheduled once per round and Flower aggregates their replies
together as usual; this does not change `fraction_train`. Group size is the
fraction of selected clients rounded down, with a minimum of one. The default
Flower strategy selects all currently available clients for evaluation; set
`M4ML_MIN_AVAILABLE_NODES` to the expected count to wait for them. If a batch
times out without all replies, remaining batches are not sent and the run
fails rather than overlapping potentially still-running evaluations. Failed
replies are still reported by Flower and make runner results partial.

Use the same evaluation setting across comparison runs. Smaller groups can
increase round duration and reduce evaluation peaks, but do not cap training
concurrency or eliminate baseline service memory, so they cannot guarantee
against host OOM. The supplied Swarm stacks bind-mount the updated application
on the SuperLink, so they do not require an image rebuild for this change.

The result directory has the same core files described above, with stack task
status and service logs in `logs/` and an additional `node` column in
`network_stats.csv`. Each sampler reads its local Docker Engine counters and
streams samples through Swarm service logs to the manager, so SSH access to
workers is not needed. Counters remain cumulative lower bounds, include
traffic at each hop and must not be summed as unique network traffic. Sampling
and log transport add CPU and network load and can affect timings. Synchronize
host clocks when comparing sample timestamps. Logs must be available through
`docker service logs`; unsupported logging drivers or failed sampler tasks
produce partial results. The runner does not collect Prometheus time series.

### MNIST memory calibration and direct-network comparison

The separate `minst_20_direct.yaml` and `minst_50_direct.yaml` files use
direct RabbitMQ connections, like `minst_90.yaml`; the original 20- and
50-client files remain unchanged. The direct 20-client file also waits for
20 registered clients. All three retain their existing 1.5 CPU and 2 GB
per-client limits. Those are ceilings, not reservations or a guarantee that
the hosts have enough memory.

The files retain their existing placement: 20 clients use local Compose,
50 use mon5 and mon6, and 90 use mon5, mon6 and mon3. Thus changes in
placement, network driver, hardware, and collection method affect a
comparison; it does not isolate client count alone. Use the same model,
training settings and per-client limits, rerun each case, and record
concurrent host activity. The 90-client configuration permits all 90
clients to evaluate concurrently.

Before attempting the larger runs, `minst_20_calibration.yaml` provides a
five-client local pilot using the first five 20-client partitions and the
same resource limits. It is not a five-client comparison experiment.
On mon5, first check that the host has ample available memory and that
port 9090 is free. Do not start it alongside another experiment. Then:

```bash
sudo docker compose -f deploy/compose/scalability/m4ml/minst_20_calibration.yaml up -d --no-build
```

In another terminal monitor `free -h`, `sudo docker stats --no-stream` and
the pilot's client logs repeatedly through training and evaluation. For
example:

```bash
sudo docker compose -f deploy/compose/scalability/m4ml/minst_20_calibration.yaml ps -a
sudo docker compose -f deploy/compose/scalability/m4ml/minst_20_calibration.yaml logs --tail 100 super_node_0
```

Record per-client peak observed memory, host available memory, swap, client
failures, and restarts. Docker stats is a snapshot and can miss peaks;
five clients do not establish the peak with 90 concurrent clients. Stop
the pilot if available memory falls dangerously, swap grows rapidly, or
clients fail:

```bash
sudo docker compose -f deploy/compose/scalability/m4ml/minst_20_calibration.yaml stop -t 0
```

After collecting logs, `docker compose` with the same file and `down`
removes the pilot's containers and network but not named volumes. Do not
start the 90-client run based on this pilot alone: its worker placements
allow 35 clients each, potentially exceeding host RAM even with the current
2 GB caps. A 1 GB host margin is not reliable protection for shared users.
The runner does not automatically monitor host memory or stop a run under
pressure; establish an appropriate budget and monitoring procedure before
scaling up. Lowering a container cap can kill the client rather than slow it
down, and may make a run invalid.

The former matrix generator and its Bash/collector workflow have been
removed. [EVALUATION_PLAN.md](EVALUATION_PLAN.md) and
[experiments.yaml](experiments.yaml) are historical references, not inputs to
the current runner.

### Analysis scripts

Open [analysis/scalability.ipynb](analysis/scalability.ipynb) with a Python
kernel containing pandas, PyYAML and matplotlib to crawl the scalability runs
into a per-run table and plot Flower versus M4ML completion times and traffic.
It reads both `results/runs/scalability` (normal) and `results/runs/noise`
(noisy); these are folder labels, not independently verified noise settings.
It reports sampled traffic, timing, accuracy and configuration metadata,
including missing data and measurement limitations. The graphs include
completed training runs with partial collection status, mark them separately
and include them in the means; inspect their errors before comparison.

`analysis/gpu_usage/`, `analysis/message_overhead/`, and `analysis/plots/`
contain independent plotting and historical analysis utilities. They are not
part of the Compose runner.
