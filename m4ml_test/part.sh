#!/bin/bash

FILE_PATH="./flower/cifar-10-batches-py/cifar10_complete.npz"
DEST_PATH="./flower/cifar-10-batches-py"

NODES=5

ALPHA_TRAIN=0.1
ALPHA_TEST=100

SUB_NODES=6
PROPORTION_EVEN=0.5
ALPHA_EVEN=1
ALPHA_UNEVEN=0.1

python3 flower/partition.py \
    --file_path "$FILE_PATH" \
    --dest_path "$DEST_PATH" \
    --nodes $NODES \
    --sub_nodes $SUB_NODES \
    --alpha_even $ALPHA_EVEN \
    --alpha_uneven $ALPHA_UNEVEN \
    --proportion $PROPORTION_EVEN \
    --superlink "superlink" \
    --m4ml \
