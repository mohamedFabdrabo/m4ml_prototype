# M4ML Prototype

This repository contains a prototype for federated learning with RDF-based
client discovery, together with a native Flower baseline and experiment
configurations. M4ML uses a monitor to match client dataset descriptions
against server queries and RabbitMQ to coordinate its components.

The instructions below cover MNIST and CIFAR-100 scalability experiments,
their network-noise variants, and an RDF client-selection experiment. Run
commands from the repository root.

## Requirements and preparation

- Python 3 with `venv`, and internet access to download the datasets and
  dependencies.
- Docker Engine and the Docker Compose plugin, with access to the local Docker
  Unix socket. The commands below use `sudo -E`; omit `sudo -E` if your user
  can access Docker directly.
- NVIDIA GPUs and a working NVIDIA Container Toolkit configuration. The
  supplied training configurations require CUDA; adjust the deployment and
  training code before using a different hardware environment.
- Java 21 and Gradle to build the M4ML application.
- Sufficient CPU, GPU memory, system memory and disk space for the selected
  number of clients. The 50- and 90-client experiments use Docker Swarm and
  need additional multi-node preparation described below.

Build the Java distribution and the Docker images used by the experiments:

```bash
gradle :app:installDist
docker build -t node:v2.0 -f deploy/docker/Dockerfile_node_pytorch_mon deploy/docker
docker build -t rabbit_plug:management -f deploy/docker/Dockerfile_rabbit deploy/docker
docker build -t m4ml-selection:v1 -f deploy/docker/Dockerfile_m4ml_selection deploy/docker
```

Use the same Docker privileges for these builds as for the runs if necessary.
The selection image is only needed for the RDF experiment. Other images,
such as Toxiproxy, are pulled by Docker as needed.

## Partition the datasets

Create a separate environment for partitioning:

```bash
python3 -m venv .venv-partition
source .venv-partition/bin/activate
python -m pip install --upgrade pip
python -m pip install -r tests/integration/requirements.txt
```

Generate the partitions needed for the experiments you intend to run:

```bash
python3 deploy/flower/partition.py --partition --dataset mnist --clients 5 --alpha 0.5 --output-dir ./datasets/mnist-partitions/5clients
python3 deploy/flower/partition.py --partition --dataset mnist --clients 10 --alpha 0.5 --output-dir ./datasets/mnist-partitions/10clients
python3 deploy/flower/partition.py --partition --dataset mnist --clients 20 --alpha 0.5 --output-dir ./datasets/mnist-partitions/20clients
python3 deploy/flower/partition.py --partition --dataset mnist --clients 50 --alpha 0.5 --output-dir ./datasets/mnist-partitions/50clients
python3 deploy/flower/partition.py --partition --dataset mnist --clients 90 --alpha 0.5 --output-dir ./datasets/mnist-partitions/90clients

python3 deploy/flower/partition.py --partition --dataset cifar100 --clients 5 --alpha 0.5 --output-dir ./datasets/cifar100-partitions/5clients
python3 deploy/flower/partition.py --partition --dataset cifar100 --clients 10 --alpha 0.5 --output-dir ./datasets/cifar100-partitions/10clients
```

The script downloads MNIST or CIFAR-100 from Hugging Face by default and
creates Dirichlet partitions with seed 42 unless `--seed` is supplied.
Regenerating a partition replaces the existing train and test directories
under its output directory. Use the same generated partitions for each
Flower/M4ML comparison.

## Running experiments

The filenames use `minst` for MNIST; this is intentional and matches the
repository. Run the commands sequentially: configurations can share container
names, ports, data and hardware. The Compose runner removes existing
containers and orphans for the selected Compose project before and after a
run; do not use it against a project already in use.

### Scalability without network noise

These direct configurations do not use Toxiproxy.

```bash
# MNIST - 5 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_5_no_proxy.yaml -o results/runs/scalability/flower/minst5
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_5_no_proxy.yaml -o results/runs/scalability/m4ml/minst5

# MNIST - 10 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_10_no_proxy.yaml -o results/runs/scalability/flower/minst10
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_10_no_proxy.yaml -o results/runs/scalability/m4ml/minst10

# MNIST - 20 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_20_no_proxy.yaml -o results/runs/scalability/flower/minst20
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_20_no_proxy.yaml -o results/runs/scalability/m4ml/minst20

# CIFAR-100 - 5 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/cifar100_5_no_proxy.yaml -o results/runs/scalability/flower/cifar100_5
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/cifar100_5_no_proxy.yaml -o results/runs/scalability/m4ml/cifar100_5

# CIFAR-100 - 10 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/cifar100_10_no_proxy.yaml -o results/runs/scalability/flower/cifar100_10
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/cifar100_10_no_proxy.yaml -o results/runs/scalability/m4ml/cifar100_10
```

### Preparing the 50- and 90-client Swarm experiments

The supplied Swarm files contain placement constraints for the original
environment. They can be adapted to other servers:

1. Initialize a Docker Swarm, join the participating hosts, and run the
   commands below on a manager. Check exact hostnames and readiness with
   `docker node ls` and `docker node inspect`.
2. In each selected 50- or 90-client YAML file, replace the original
   `node.hostname` constraints with your hostnames and adjust client placement
   and resource limits to suit the machines. Keep paired Flower and M4ML
   placements comparable. Infrastructure services have manager constraints.
3. Configure GPU access on the client hosts. The supplied stacks constrain
   clients to nodes labeled `gpu=true`; label the appropriate nodes from the
   manager, for example `docker node update --label-add gpu=true NODE`. Configure
   NVIDIA as the Docker default runtime on those hosts and verify GPU access
   inside containers. Swarm does not reserve or isolate a GPU per client.
4. Swarm does not build images or copy bind-mounted files. Make the referenced
   images available on each eligible node, including `node:v2.0` for the
   samplers and `rabbit_plug:management` for M4ML. Make the repository,
   Java distribution, generated partitions, configurations and other bind
   mounts available at the same resolved absolute paths on every node where
   the corresponding services can run. Shared storage or consistent copies
   can be used. Ensure the manager can access the full test data.
5. In every `--nodes` argument, list the **exact Swarm hostnames of all nodes
   that may run stack tasks**, including the manager when it runs services.
   The examples below use `NODE1`, `NODE2` and `NODE3` as placeholders: set
   them to distinct hostnames in your shell, and add or remove arguments to
   match your deployment. Changing `--nodes` alone does not change placement
   constraints in the YAML files.

The runner refuses to replace an existing stack with the same name. It creates
temporary samplers and removes its stack and samplers after collection.
Each sampler mounts its host's Docker socket, which grants root-equivalent
control of that host even when mounted read-only. Run only on authorized
hosts. Ensure the hosts have enough capacity and monitor them during large
runs; per-client memory limits are not reservations.

After adapting the YAML and setting the hostname variables, run:

```bash
# MNIST - 50 clients
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/flower/minst_50_no_proxy.yaml --stack-name flower50 --nodes "$NODE1" "$NODE2" -o results/runs/scalability/flower/minst50 --summary-only
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/m4ml/minst_50_no_proxy.yaml --stack-name m4ml50 --nodes "$NODE1" "$NODE2" -o results/runs/scalability/m4ml/minst50 --summary-only

# MNIST - 90 clients
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/flower/minst_90.yaml --stack-name flower90 --nodes "$NODE1" "$NODE2" "$NODE3" -o results/runs/scalability/flower/minst90 --summary-only
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/m4ml/minst_90_no_proxy.yaml --stack-name m4ml90 --nodes "$NODE1" "$NODE2" "$NODE3" -o results/runs/scalability/m4ml/minst90 --summary-only
```

### Experiments with network noise

These variants use Toxiproxy. By default, the profile in
`deploy/resources/toxic_profiles/default` applies an upstream timeout with
toxicity 0.5. `TOXICS_PROFILE_DIR` can select another profile; set it to the
absolute path of `deploy/resources/toxic_profiles/none` for a proxy without
impairment. The Flower proxy handles gRPC traffic, while the M4ML proxy
handles RabbitMQ AMQP traffic, so identical toxic settings do not necessarily
produce equivalent effects.

```bash
# MNIST - 5 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_5.yaml -o results/runs/noise/flower/minst5
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_5.yaml -o results/runs/noise/m4ml/minst5

# MNIST - 10 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_10.yaml -o results/runs/noise/flower/minst10
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_10.yaml -o results/runs/noise/m4ml/minst10

# MNIST - 20 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_20.yaml -o results/runs/noise/flower/minst20
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_20.yaml -o results/runs/noise/m4ml/minst20

# CIFAR-100 - 5 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/cifar100_5.yaml -o results/runs/noise/flower/cifar100_5
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/cifar100_5.yaml -o results/runs/noise/m4ml/cifar100_5

# CIFAR-100 - 10 clients
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/cifar100_10.yaml -o results/runs/noise/flower/cifar100_10
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/cifar100_10.yaml -o results/runs/noise/m4ml/cifar100_10

# MNIST - 50 clients (Swarm)
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/flower/minst_50_with_proxy.yaml --stack-name flower50 --nodes "$NODE1" "$NODE2" -o results/runs/noise/flower/minst50 --summary-only
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/m4ml/minst_50.yaml --stack-name m4ml50 --nodes "$NODE1" "$NODE2" -o results/runs/noise/m4ml/minst50 --summary-only

# MNIST - 90 clients (Swarm)
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/flower/minst_90_with_proxy.yaml --stack-name flower90 --nodes "$NODE1" "$NODE2" "$NODE3" -o results/runs/noise/flower/minst90 --summary-only
sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/m4ml/minst_90.yaml --stack-name m4ml90 --nodes "$NODE1" "$NODE2" "$NODE3" -o results/runs/noise/m4ml/minst90 --summary-only
```

### RDF client-selection experiment

Generate the CIFAR-100 10-client partitions and build the selection image
before running:

```bash
sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/cifar100_10_selection.yaml -o results/runs/client_selection/m4ml/cifar100_10
```

This configuration defaults to RDF selection. See
[deployment documentation](deploy/README.md) for additional selection modes
and limitations.

## Results and comparison

Each command writes to a new timestamped directory under its `-o` path.
Results include the input and resolved configurations, logs, round-level
`metrics.csv`, `training_summary.json`, network samples and summary, and
`status.json`. Inspect the status and errors before comparing runs. Swarm
`--summary-only` skips client and other non-SuperLink service logs; omit it
when those logs are needed.

Docker network counters are sampled cumulative lower bounds and include
control traffic and repeated forwarding across containers; do not sum them as
unique network traffic. Hardware, placement, timing, proxy topology and
client availability can affect comparisons. Keep the data partitions and
training settings consistent across paired runs.

See [experiments/README.md](experiments/README.md) for runner options,
measurement limitations and analysis tools, and
[deploy/README.md](deploy/README.md) for deployment details.

## Repository layout

- `app/` and `lib/`: Java application and M4ML components.
- `benchmarks/baselines/`: Flower training applications and baselines.
- `deploy/`: Docker images, Compose/Swarm configurations, dataset
  partitioning, RDF resources and proxy profiles.
- `experiments/`: experiment runners and analysis scripts.
- `tests/`: integration and other tests.

## License

Copyright 2026 Anonymous. Unless otherwise noted, this project is licensed
under the [Apache License 2.0](LICENSE). Third-party baselines retain their
own license terms; see their respective license files.
