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

The quickstart ServerApp optionally accepts `M4ML_MIN_AVAILABLE_NODES` in the
SuperLink environment. When set, Flower waits for that many registered nodes
before sampling; if they do not register, the runner can time out. The
50-client M4ML stack sets it to 50. Other stacks retain Flower's default
unless they explicitly set it. With the option set, the minimum training
sample is the configured fraction of that count, and the minimum evaluation
sample is the full count.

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

The former matrix generator and its Bash/collector workflow have been
removed. [EVALUATION_PLAN.md](EVALUATION_PLAN.md) and
[experiments.yaml](experiments.yaml) are historical references, not inputs to
the current runner.

### Analysis scripts

`analysis/gpu_usage/`, `analysis/message_overhead/`, and `analysis/plots/`
contain independent plotting and historical analysis utilities. They are not
part of the Compose runner.
