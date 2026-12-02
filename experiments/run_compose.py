#!/usr/bin/env python3
"""Run an existing Compose experiment and collect comparable measurements."""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPOSE = ROOT / "deploy/compose/node-compose/node_standard.generated.yaml"
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
METRIC = re.compile(r"'([^']+)':\s*(" + NUMBER + r")")
EXIT = re.compile(r"Flower run CLI exited with code (\d+)")
ROUND_PROGRESS = re.compile(r"\[ROUND\s+(\d+)(?:/(\d+))?\]")
TIMESTAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z)")
SERVERAPP_FAILURE = re.compile(
    r"\[M4ML\] (?:ServerApp failed during strategy\.start|Global evaluation failed): (.+)"
)
TRAFFIC_SERVICES = {"superlink", "rabbitmq", "monitor", "toxiproxy"}


def command(args: list[str], check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{' '.join(args)} timed out after {timeout:g} seconds") from exc
    if check and result.returncode:
        raise RuntimeError(f"{' '.join(args)} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result


def compose(path: Path, *args: str, check: bool = True,
            timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return command(["docker", "compose", "-f", str(path), *args], check=check, timeout=timeout)


def timestamp(line: str) -> float | None:
    match = TIMESTAMP.search(line)
    return datetime.fromisoformat(match.group(1).replace("Z", "+00:00")).timestamp() if match else None


def parse_training(text: str) -> dict:
    """Parse Flower ServerApp metrics without inventing timestamps for buffered output."""
    rounds: dict[int, dict] = {}
    configured = exit_code = None
    algorithm = None
    proximal_mu = None
    seed = None
    current = 0
    started = ended = None
    strategy_elapsed = None
    app_errors = []
    for raw in text.splitlines():
        line = ANSI.sub("", raw)
        match = SERVERAPP_FAILURE.search(line)
        if match and match.group(1) not in app_errors:
            app_errors.append(match.group(1))
        if "Flower run CLI started" in line and started is None:
            started = timestamp(line)
        match = EXIT.search(line)
        if match:
            exit_code, ended = int(match.group(1)), timestamp(line)
        match = re.search(r"Number of rounds:\s*(\d+)", line)
        if match:
            configured = int(match.group(1))
        match = re.search(r"ServerApp starting: algorithm=([A-Za-z]+).*?proximal_mu=(" + NUMBER + r")", line)
        if not match:
            match = re.search(r"\[M4ML\] Algorithm: ([A-Za-z]+); proximal_mu=(" + NUMBER + r")", line)
        if match:
            algorithm, proximal_mu = match.group(1), float(match.group(2))
        match = re.search(r"ServerApp starting:.*?\bseed=(\d+)", line)
        if match:
            seed = int(match.group(1))
        match = re.search(r"ServerApp strategy completed in (" + NUMBER + r")s", line)
        if match:
            strategy_elapsed = float(match.group(1))
        match = re.search(
            r"Global evaluation completed: round=(\d+),.*?loss=(" + NUMBER +
            r"), accuracy=(" + NUMBER + r")", line,
        )
        if match:
            row = rounds.setdefault(int(match.group(1)), {"round": int(match.group(1))})
            row.update(global_eval_loss=float(match.group(2)), global_eval_acc=float(match.group(3)))
        match = re.search(r"Initial global evaluation results:\s*(\{.*\})", line)
        if match:
            rounds.setdefault(0, {"round": 0}).update(
                {key: float(value) for key, value in METRIC.findall(match.group(1))}
            )
        match = re.search(r"Aggregated MetricRecord:\s*(\{.*\})", line)
        if not match:
            continue
        values = {key: float(value) for key, value in METRIC.findall(match.group(1))}
        if "train_loss" in values:
            current += 1
        if current:
            rounds.setdefault(current, {"round": current}).update(values)
    complete = (
        exit_code == 0 and configured is not None
        and all("train_loss" in rounds.get(n, {}) and
                ("eval_loss" in rounds[n] or "eval_acc" in rounds[n])
                for n in range(1, configured + 1))
        and current == configured
    )
    return {
        "rounds": [rounds[n] for n in sorted(rounds)],
        "configured_rounds": configured,
        "finished_rounds": configured if complete else None,
        "cli_exit_code": exit_code,
        "algorithm": algorithm,
        "proximal_mu": proximal_mu,
        "seed": seed,
        "serverapp_errors": app_errors,
        "flower_elapsed_s": round(ended - started, 3) if started is not None and ended is not None else None,
        "flower_elapsed_scope": "CLI start to CLI exit, from container log timestamps",
        "strategy_elapsed_s": strategy_elapsed,
        "strategy_elapsed_scope": "ServerApp monotonic timer around strategy.start, when logged",
        "per_round_elapsed": "unavailable: Flower output can be buffered before Docker timestamps it",
    }


def docker_socket() -> str:
    host = os.environ.get("DOCKER_HOST") if not os.environ.get("DOCKER_CONTEXT") else None
    if not host:
        result = command(["docker", "context", "inspect", "--format", "{{json .Endpoints.docker.Host}}"])
        host = json.loads(result.stdout)
    if not isinstance(host, str) or not host.startswith("unix://"):
        raise RuntimeError("Network sampling requires a local Docker Unix socket; remote Docker contexts are not supported.")
    path = host[len("unix://"):]
    connection = UnixHTTPConnection(path)
    try:
        connection.request("GET", "/_ping")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Docker daemon health check returned HTTP {response.status}")
        response.read()
    finally:
        connection.close()
    return path


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str):
        super().__init__("localhost", timeout=5)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def container_stats(socket_path: str, container_id: str) -> tuple[int, int]:
    connection = UnixHTTPConnection(socket_path)
    try:
        connection.request("GET", f"/v1.41/containers/{container_id}/stats?stream=false&one-shot=true")
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"Docker stats for {container_id[:12]}: HTTP {response.status}: {body.decode(errors='replace')}")
        data = json.loads(body)
        networks = data.get("networks")
        if not isinstance(networks, dict) or not networks:
            raise RuntimeError(f"Docker stats for {container_id[:12]} have no network counters")
        return (sum(int(v["rx_bytes"]) for v in networks.values()),
                sum(int(v["tx_bytes"]) for v in networks.values()))
    finally:
        connection.close()


def traffic_service(service: str) -> bool:
    return service in TRAFFIC_SERVICES or service.startswith(("super_node_", "supernode_", "super-node-"))


class NetworkSampler:
    def __init__(self, path: Path, socket_path: str, services: list[str], interval: float):
        self.path, self.socket_path, self.interval = path, socket_path, interval
        self.services = [s for s in services if traffic_service(s)]
        self.samples: list[dict] = []
        self.errors: set[str] = set()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name="network-sampler")

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join()

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                listing = compose(self.path, "ps", "--all", "--format", "json", timeout=10).stdout
                if listing.strip().startswith("["):
                    entries = json.loads(listing)
                else:
                    entries = [json.loads(line) for line in listing.splitlines() if line.strip()]
                for entry in entries:
                    service = entry["Service"]
                    if service not in self.services or entry["State"] != "running":
                        continue
                    try:
                        received, sent = container_stats(self.socket_path, entry["ID"])
                    except (OSError, RuntimeError, ValueError, KeyError) as exc:
                        self.errors.add(str(exc))
                        continue
                    self.samples.append({
                        "timestamp": time.time(), "service": service,
                        "container_id": entry["ID"], "container": entry["Name"],
                        "received_bytes": received, "sent_bytes": sent,
                    })
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                self.errors.add(str(exc))
            self.stop_event.wait(self.interval)


def summarize_network(samples: list[dict], services: list[str], ended_at: float,
                      interval: float, errors: set[str]) -> dict:
    latest: dict[str, dict] = {}
    resets: set[str] = set()
    for sample in samples:
        previous = latest.get(sample["container_id"])
        if previous and (sample["received_bytes"] < previous["received_bytes"]
                         or sample["sent_bytes"] < previous["sent_bytes"]):
            resets.add(sample["container_id"])
        latest[sample["container_id"]] = sample
    sampled = {entry["service"] for entry in latest.values()}
    missing = sorted(set(services) - sampled)
    containers = []
    for entry in latest.values():
        age = round(max(0.0, ended_at - entry["timestamp"]), 3)
        containers.append({**entry, "sample_age_at_collection_s": age,
                           "coverage": "last observed; may omit later traffic"})
    return {
        "source": "Docker Engine network counters",
        "units": "bytes",
        "measurement": "Cumulative per-container interface counters since container creation; last observed sample.",
        "limitations": "Polling can miss traffic after the last sample, especially for exited containers. "
                       "Traffic forwarded across containers appears at each hop; do not sum it as unique bytes. "
                       "Counters include control and monitoring traffic.",
        "sampling_interval_s": interval,
        "containers": sorted(containers, key=lambda x: (x["service"], x["container_id"])),
        "missing_services": missing,
        "counter_reset_container_ids": sorted(resets),
        "sampling_errors": sorted(errors),
    }


def save_results(path: Path, output: Path, started: float, sampled_until: float,
                 services: list[str], sampler: NetworkSampler,
                 run_error: str | None) -> bool:
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    errors = [run_error] if run_error else []
    (output / "compose.yaml").write_bytes(path.read_bytes())
    config = compose(path, "config", check=False)
    (output / "compose.config.yaml").write_text(config.stdout, encoding="utf-8")
    if config.returncode:
        errors.append(f"Could not collect Compose config: {config.stderr.strip()}")
    ps = compose(path, "ps", "--all", check=False)
    (logs / "containers.txt").write_text(ps.stdout + ps.stderr, encoding="utf-8")
    if ps.returncode:
        errors.append(f"Could not collect container status: {ps.stderr.strip()}")
    for service in services:
        result = compose(path, "logs", "--no-color", "--timestamps", service, check=False)
        (logs / f"{service}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            errors.append(f"Could not collect {service} logs: {result.stderr.strip()}")
    superlink = logs / "superlink.log"
    training = parse_training(superlink.read_text(encoding="utf-8", errors="replace")) if superlink.exists() else parse_training("")
    rows = training.pop("rounds")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["round", "elapsed_s", "train_loss", "eval_loss", "eval_acc",
                  "global_eval_loss", "global_eval_acc"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "training_summary.json").write_text(json.dumps(training, indent=2) + "\n", encoding="utf-8")
    for failure in training["serverapp_errors"]:
        errors.append(f"Flower ServerApp: {failure}")
    if training["finished_rounds"] is None:
        errors.append("Flower completion and all configured rounds could not be verified.")
    ended = time.time()
    network = summarize_network(sampler.samples, sampler.services, sampled_until, sampler.interval, sampler.errors)
    with (output / "network_stats.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["timestamp", "service", "container_id", "container", "received_bytes", "sent_bytes"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sampler.samples)
    (output / "network_summary.json").write_text(json.dumps(network, indent=2) + "\n", encoding="utf-8")
    incomplete_network = bool(network["missing_services"] or network["counter_reset_container_ids"] or sampler.errors)
    if incomplete_network:
        errors.append("Network sampling incomplete; inspect network_summary.json.")
    status = {
        "status": "partial" if errors else "collected",
        "training_completed": training["finished_rounds"] is not None,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "collected_at": datetime.fromtimestamp(ended, timezone.utc).isoformat(),
        "compose_file": str(path),
        "traffic_metrics": "partial" if incomplete_network else "sampled_lower_bounds",
        "errors": errors,
    }
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return not errors


def positive(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number") from exc
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def report_progress(logs: str, elapsed: float) -> None:
    rounds = ROUND_PROGRESS.findall(ANSI.sub("", logs))
    if rounds:
        current, total = rounds[-1]
        progress = f"last logged round {current}" + (f"/{total}" if total else "")
    else:
        progress = "no round logged yet"
    print(f"Waiting for Flower: {elapsed:.0f}s elapsed, {progress} "
          "(Flower output may be buffered).", flush=True)


def prepare_output_directory(directory: Path) -> None:
    missing = []
    current = directory
    while not current.exists():
        missing.append(current)
        current = current.parent
    if not current.is_dir():
        raise NotADirectoryError(f"Output directory parent is not a directory: {current}")
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    for path in reversed(missing):
        try:
            path.mkdir()
        except FileExistsError:
            if not path.is_dir():
                raise
        else:
            if uid and gid:
                os.chown(path, int(uid), int(gid))
    if not directory.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {directory}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--compose-file", type=Path, default=DEFAULT_COMPOSE)
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("results/runs/manual"),
        help="directory for timestamped run subdirectories (relative to repository root by default)",
    )
    parser.add_argument("--timeout-seconds", type=positive, default=os.environ.get("RUN_TIMEOUT_SECONDS", "14400"))
    parser.add_argument("--sample-interval-seconds", type=positive, default=1.0)
    args = parser.parse_args()
    path = (ROOT / args.compose_file).resolve()
    if not path.is_file():
        parser.error(f"Compose file not found: {path}")
    output_dir = (ROOT / args.output_dir.expanduser()).resolve()
    prepare_output_directory(output_dir)
    socket_path = docker_socket()
    compose(path, "config", "--quiet")
    services = compose(path, "config", "--services").stdout.splitlines()
    if "superlink" not in services:
        raise RuntimeError("Compose file must define a superlink service.")
    compose(path, "down", "--remove-orphans")
    started = time.time()
    deadline = time.monotonic() + args.timeout_seconds
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output = output_dir / run_id
    sampler = NetworkSampler(path, socket_path, services, args.sample_interval_seconds)
    sampler.start()
    run_error = None
    collected = False
    try:
        print(f"Starting Compose services; results will be saved to {output}", flush=True)
        compose(path, "up", "-d", timeout=args.timeout_seconds)
        print("Compose services started; waiting for Flower to finish.", flush=True)
        next_progress = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = compose(path, "logs", "--no-color", "superlink", check=False,
                             timeout=min(30, max(0.1, deadline - time.monotonic())))
            if result.returncode:
                print(f"WARNING: Could not read SuperLink logs: {result.stderr.strip()}", file=sys.stderr)
            matches = EXIT.findall(result.stdout)
            if matches:
                if int(matches[-1]) != 0:
                    run_error = f"Flower run CLI exited with code {matches[-1]}."
                break
            now = time.monotonic()
            if now >= next_progress:
                report_progress(result.stdout, time.monotonic() - (deadline - args.timeout_seconds))
                next_progress = now + 30
            time.sleep(min(5, max(0, deadline - time.monotonic())))
        else:
            run_error = f"Timed out after {args.timeout_seconds:g} seconds."
    except (RuntimeError, OSError, KeyboardInterrupt) as exc:
        run_error = "Interrupted." if isinstance(exc, KeyboardInterrupt) else str(exc)
    finally:
        print("Stopping network sampling and collecting results...", flush=True)
        sampler.stop()
        sampled_until = time.time()
        try:
            collected = save_results(path, output, started, sampled_until, services, sampler, run_error)
        finally:
            print("Stopping Compose services...", flush=True)
            result = compose(path, "down", "--remove-orphans", check=False)
            if result.returncode:
                message = f"Compose cleanup failed: {result.stderr.strip()}"
                print(f"ERROR: {message}", file=sys.stderr)
                status_path = output / "status.json"
                if status_path.exists():
                    status = json.loads(status_path.read_text(encoding="utf-8"))
                    status["status"] = "partial"
                    status["errors"].append(message)
                    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
                collected = False
            uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
            if uid and gid and output.exists():
                for item in [output, *output.rglob("*")]:
                    os.chown(item, int(uid), int(gid))
    print(f"Results saved to {output}")
    return 0 if collected else 1


if __name__ == "__main__":
    try:
        def interrupt(_signum: int, _frame: object) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        sys.exit(main())
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
