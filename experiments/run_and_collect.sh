#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
RUN_TIMEOUT_SECONDS=${RUN_TIMEOUT_SECONDS:-14400}
COMPOSE_FILE="$ROOT/deploy/compose/node-compose/node_standard.generated.yaml"
COMPOSE_FILE_SET=0
COMPOSE_ACTIVE=0

cleanup() {
  local exit_status=$?
  trap - EXIT INT TERM
  if (( COMPOSE_ACTIVE )); then
    echo "Removing Compose containers and orphans for $COMPOSE_FILE"
    if ! docker compose -f "$COMPOSE_FILE" down --remove-orphans; then
      echo "ERROR: Compose cleanup failed for $COMPOSE_FILE" >&2
      (( exit_status != 0 )) || exit_status=1
    fi
  fi
  exit "$exit_status"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

usage() {
  cat <<'EOF'
Usage: run_and_collect.sh [--compose-file PATH] [--timeout-seconds SECONDS]

Run one generated M4ML Compose deployment, collect its results, then stop it.
The Compose file must contain a `superlink` service that logs the M4ML
"Flower run CLI exited with code N" completion marker.

Options:
  -f, --compose-file PATH    Compose file to run
      --timeout-seconds N    Maximum wait for Flower (default: RUN_TIMEOUT_SECONDS
                             environment variable, or 14400 seconds)
  -h, --help                 Show this help
EOF
}

while (($#)); do
  case "$1" in
    -f|--compose-file)
      (($# >= 2)) || { echo "Missing path after $1" >&2; exit 2; }
      ((COMPOSE_FILE_SET == 0)) || { echo "Specify the Compose file only once." >&2; exit 2; }
      COMPOSE_FILE=$2
      COMPOSE_FILE_SET=1
      shift 2
      ;;
    --timeout-seconds)
      (($# >= 2)) || { echo "Missing value after $1" >&2; exit 2; }
      RUN_TIMEOUT_SECONDS=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if ((COMPOSE_FILE_SET == 1)); then
        echo "Unexpected positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      COMPOSE_FILE=$1
      COMPOSE_FILE_SET=1
      shift
      ;;
  esac
done

if [[ "$COMPOSE_FILE" != /* ]]; then
  COMPOSE_FILE="$ROOT/$COMPOSE_FILE"
fi
if ! resolved_compose=$(realpath -e "$COMPOSE_FILE" 2>/dev/null); then
  echo "Compose file not found: $COMPOSE_FILE" >&2
  exit 2
fi
COMPOSE_FILE=$resolved_compose

if ! [[ "$RUN_TIMEOUT_SECONDS" =~ ^[0-9]+$ ]] || (( RUN_TIMEOUT_SECONDS <= 0 )); then
  echo "Timeout must be a positive integer" >&2
  exit 2
fi

cd "$ROOT"
docker compose -f "$COMPOSE_FILE" config --quiet
services=$(docker compose -f "$COMPOSE_FILE" config --services)
if ! grep -Fxq superlink <<<"$services"; then
  echo "Compose file must define a superlink service." >&2
  exit 2
fi

# Remove stale services from this project, including services removed from the
# current Compose file, so the completion marker belongs to this run.
docker compose -f "$COMPOSE_FILE" down --remove-orphans
START_TIME=$(date -u +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
RUN_ID=$(date -u +%Y%m%d-%H%M%S%N)
OUTPUT="$ROOT/results/runs/manual/$RUN_ID"

echo "Starting Compose services; results will be saved to $OUTPUT"
COMPOSE_ACTIVE=1
docker compose -f "$COMPOSE_FILE" up -d

deadline=$(( $(date +%s) + RUN_TIMEOUT_SECONDS ))
exit_code=
while (( $(date +%s) < deadline )); do
  if logs=$(docker compose -f "$COMPOSE_FILE" logs --no-color --since "$START_ISO" superlink 2>&1); then
    marker=$(grep -Eo 'Flower run CLI exited with code [0-9]+' <<<"$logs" | tail -n 1 || true)
    if [[ -n "$marker" ]]; then
      exit_code=${marker##* }
      break
    fi
  else
    echo "$logs" >&2
  fi
  sleep 5
done

if [[ -z "$exit_code" ]]; then
  echo "Timed out waiting for the Flower run to exit after ${RUN_TIMEOUT_SECONDS}s." >&2
  echo "Collecting partial logs before removing the Compose containers." >&2
  set +e
  python3 experiments/collect_compose_results.py \
    --compose-file "$COMPOSE_FILE" \
    --start-time "$START_TIME" \
    --output "$OUTPUT"
  collect_status=$?
  if [[ ! -f "$OUTPUT/status.json" ]]; then
    echo "Collector did not write the expected run status: $OUTPUT/status.json" >&2
    collect_status=1
  fi
  set -e
  if (( collect_status != 0 )); then
    echo "Partial result collection reported errors; inspect $OUTPUT/status.json" >&2
  fi
  if [[ ${SUDO_UID:-0} -gt 0 && -d "$OUTPUT" ]]; then
    chown -R "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$OUTPUT"
  fi
  exit 1
fi

if [[ "$exit_code" != 0 ]]; then
  echo "Flower run CLI exited with code $exit_code; collecting logs before shutdown." >&2
fi

set +e
python3 experiments/collect_compose_results.py \
  --compose-file "$COMPOSE_FILE" \
  --start-time "$START_TIME" \
  --output "$OUTPUT"
collect_status=$?
if [[ ! -f "$OUTPUT/status.json" ]]; then
  echo "Collector did not write the expected run status: $OUTPUT/status.json" >&2
  collect_status=1
fi
docker compose -f "$COMPOSE_FILE" down --remove-orphans
down_status=$?
if (( down_status == 0 )); then
  COMPOSE_ACTIVE=0
fi
set -e

if [[ ${SUDO_UID:-0} -gt 0 ]]; then
  chown -R "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$OUTPUT"
fi

if (( exit_code != 0 )); then
  echo "Flower run failed (exit code $exit_code); results are in $OUTPUT" >&2
  exit 1
fi
if (( collect_status != 0 )); then
  echo "Result collection reported errors; inspect $OUTPUT/status.json" >&2
  exit "$collect_status"
fi
if (( down_status != 0 )); then
  echo "Results were collected, but Compose shutdown failed." >&2
  exit "$down_status"
fi

echo "Run completed and results collected: $OUTPUT"
