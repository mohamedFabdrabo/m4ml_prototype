#!/bin/bash

N_ITER=1

DEPLOY="compose/fedprox_standard.yaml"

RESULT="results/$(date +%Y-%m-%d_%H-%M-%S)_$(cat $DEPLOY | grep -E "supernode_[0-9]+" | wc -l)"
mkdir $RESULT
cp $DEPLOY $RESULT

echo "timestamp, utilization.gpu [%], utilization.memory [%], memory.used [MiB]" > $RESULT/gpu_log.csv

for i in $(seq $N_ITER)
do
	echo "Starting $i iteration."
	nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used --format=csv,noheader -l 1 >> $RESULT/gpu_log.csv &
	NVIDIA_PID=$!
	sudo docker compose -f $DEPLOY up --abort-on-container-failure
	kill $NVIDIA_PID
	sudo docker logs superlink 2>/dev/null | cut -d":" -f2- > "$RESULT/run_log_$i"
	sudo docker container cp prometheus:/prometheus "$RESULT/prometheus"
	echo "Finished $i iteration."
	sleep 10
done
