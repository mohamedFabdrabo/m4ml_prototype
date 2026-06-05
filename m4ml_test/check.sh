#!/bin/bash

DEPLOY="compose/fedprox_standard20.yaml"
TOML="baselines/fedprox/pyproject.toml"

RESULT="results/20_clients_MNIST_0_0_standard"
mkdir $RESULT
cp $DEPLOY $RESULT
cp $TOML $RESULT

sudo docker compose -f $DEPLOY up --abort-on-container-failure
sudo docker logs superlink 2>/dev/null | cut -d":" -f2- > "$RESULT/run_log_$i"
sudo docker compose -f $DEPLOY down -v
