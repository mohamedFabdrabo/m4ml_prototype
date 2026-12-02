#!/bin/bash

DEPLOY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEST_PATH="$DEPLOY_DIR/flower/cifar-10-batches-py"
if command -v python3 >/dev/null 2>&1 && python3 --version >/dev/null 2>&1; then
    PYTHON=(python3)
elif command -v python >/dev/null 2>&1 && python --version >/dev/null 2>&1; then
    PYTHON=(python)
elif command -v py >/dev/null 2>&1 && py -3 --version >/dev/null 2>&1; then
    PYTHON=(py -3)
else
    echo "Python 3 was not found." >&2
    exit 1
fi

"${PYTHON[@]}" "$DEPLOY_DIR/flower/partition.py" \
    --dest_path "$DEST_PATH" \
    --superlink "superlink" \
    --m4ml \
    --compose_output "$DEPLOY_DIR/compose/node-compose/node_standard.generated.yaml"
