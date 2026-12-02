#!/usr/bin/env bash

commands=(
    "sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/flower/minst_50_no_proxy.yaml --stack-name flower50 --nodes mon5 mon6 -o results/runs/scalability/flower/minst50 --summary-only"
    "sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/m4ml/minst_50_no_proxy.yaml --stack-name m4ml50 --nodes mon5 mon6 -o results/runs/scalability/m4ml/minst50 --summary-only"
    "sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/flower/minst_90.yaml --stack-name flower90 --nodes mon5 mon6 mon3.lab.cs.uni-potsdam.de -o results/runs/scalability/flower/minst90 --summary-only"
    "sudo -E python3 experiments/run_swarm.py -f deploy/compose/scalability/m4ml/minst_90_no_proxy.yaml --stack-name m4ml90 --nodes mon5 mon6 mon3.lab.cs.uni-potsdam.de -o results/runs/scalability/m4ml/minst90 --summary-only"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_5_no_proxy.yaml -o results/runs/scalability/flower/minst5"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_5_no_proxy.yaml -o results/runs/scalability/m4ml/minst5"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_10_no_proxy.yaml -o results/runs/scalability/flower/minst10"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_10_no_proxy.yaml -o results/runs/scalability/m4ml/minst10"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/minst_20_no_proxy.yaml -o results/runs/scalability/flower/minst20"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/minst_20_no_proxy.yaml -o results/runs/scalability/m4ml/minst20"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/cifar100_5_no_proxy.yaml -o results/runs/scalability/flower/cifar100_5"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/cifar100_5_no_proxy.yaml -o results/runs/scalability/m4ml/cifar100_5"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/flower/cifar100_10_no_proxy.yaml -o results/runs/scalability/flower/cifar100_10"
    "sudo -E python3 experiments/run_compose.py -f deploy/compose/scalability/m4ml/cifar100_10_no_proxy.yaml -o results/runs/scalability/m4ml/cifar100_10"
)

for cmd in "${commands[@]}"; do
    echo "[$(date)] Starting: $cmd"

    bash -c "$cmd"
    exit_code=$?

    echo "[$(date)] Finished with exit code: $exit_code"

    sleep 30
done

echo "All 14 commands have finished."