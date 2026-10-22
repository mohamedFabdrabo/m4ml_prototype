#!/bin/bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DEPLOY="$ROOT_DIR/deploy/compose/mnist/fedprox_standard20.yaml"
TOML="$ROOT_DIR/benchmarks/baselines/fedprox/pyproject.toml"

RESULT="$ROOT_DIR/results/runs/20_clients_MNIST_0_0_standard"
mkdir $RESULT
cp $DEPLOY $RESULT
cp $TOML $RESULT

sudo docker compose -f $DEPLOY up --abort-on-container-failure
sudo docker logs superlink 2>/dev/null | cut -d":" -f2- > "$RESULT/run_log_$i"
sudo docker compose -f $DEPLOY down -v
