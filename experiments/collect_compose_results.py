#!/usr/bin/env python3
"""Collect Flower logs and Compose container network metrics from a completed run."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

if __package__:
    from .run_experiments import parse_superlink_log, write_metrics_csv
else:
    from run_experiments import parse_superlink_log, write_metrics_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPOSE = ROOT / "deploy" / "compose" / "node-compose" / "node_standard.generated.yaml"


def parse_timestamp(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise argparse.ArgumentTypeError("use Unix seconds or an ISO-8601 timestamp") from exc
        if parsed.tzinfo is None:
            raise argparse.ArgumentTypeError("ISO-8601 timestamps must include a timezone")
        return parsed.timestamp()


def compose(compose_file: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["docker", "compose", "-f", str(compose_file), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"docker compose {' '.join(args)} failed: {message}")
    return result


def default_output_dir() -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return ROOT / "results" / "runs" / "manual" / run_id


PROMETHEUS_URL = "http://127.0.0.1:9090"
PROXY_COUNTERS = {
    "toxiproxy_proxy_sent_bytes_total": "sent_bytes",
    "toxiproxy_proxy_received_bytes_total": "received_bytes",
}
SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTPE]?i?B)\s*$", re.IGNORECASE)
NETWORK_SERVICES = {"superlink", "rabbitmq", "monitor", "toxiproxy"}


def prometheus_request(endpoint: str, params: dict[str, str]) -> list[dict]:
    url = f"{PROMETHEUS_URL}/api/v1/{endpoint}?{urlencode(params)}"
    try:
        with urlopen(url, timeout=30) as response:
            payload = json.loads(response.read())
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Prometheus {endpoint} request failed: {exc}") from exc
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus {endpoint} query failed: {payload.get('error', 'unknown error')}")
    return payload.get("data", {}).get("result", [])


def collect_prometheus_metrics(
    services: list[str], started_at: float, ended_at: float
) -> tuple[list[dict], dict]:
    if "prometheus" not in services:
        raise RuntimeError("Compose file has no Prometheus service.")

    proxy = "flower-proxy"
    duration_s = max(1, int(ended_at - started_at) + 1)
    step_s = 5
    rows = []
    summary = {
        "source": "Prometheus Toxiproxy counters",
        "proxy": proxy,
        "scope": "Flower SuperNodes and SuperLink",
        "units": "bytes",
        "interval_start_utc": datetime.fromtimestamp(started_at, timezone.utc).isoformat(),
        "interval_end_utc": datetime.fromtimestamp(ended_at, timezone.utc).isoformat(),
        "method": "Prometheus increase() over the run interval; directional counters reported separately",
    }

    for metric, direction in PROXY_COUNTERS.items():
        selector = f'{metric}{{proxy="{proxy}"}}'
        series_list = prometheus_request("query_range", {
            "query": selector,
            "start": f"{started_at:.3f}",
            "end": f"{ended_at:.3f}",
            "step": f"{step_s}s",
        })
        matching_series = [
            series for series in series_list
            if series.get("metric", {}).get("proxy") == proxy
        ]
        if not matching_series:
            raise RuntimeError(f"Prometheus returned no {metric} series for proxy {proxy}.")
        for series in matching_series:
            labels = series.get("metric", {})
            for timestamp, value in series.get("values", []):
                rows.append({
                    "timestamp": timestamp,
                    "metric": metric,
                    "labels": json.dumps(labels, sort_keys=True),
                    "value_bytes": value,
                })

        increased = prometheus_request("query", {
            "query": f"sum(increase({selector}[{duration_s}s]))",
            "time": f"{ended_at:.3f}",
        })
        if not increased:
            raise RuntimeError(f"Prometheus could not calculate {metric} increase for proxy {proxy}.")
        summary[direction] = round(sum(float(item["value"][1]) for item in increased))

    return rows, summary


def parse_byte_size(value: str) -> int:
    match = SIZE_RE.fullmatch(value)
    if not match:
        raise ValueError(f"Unrecognized Docker stats byte value: {value!r}")
    magnitude = float(match.group(1))
    unit = match.group(2).upper()
    prefix = unit[0] if unit != "B" else ""
    power = "KMGTPE".find(prefix) + 1 if prefix else 0
    base = 1024 if "I" in unit else 1000
    return round(magnitude * base**power)


def parse_docker_stats(text: str, service: str) -> list[dict]:
    records = []
    for line in text.splitlines():
        if not line.strip():
            continue
        container, network_io = line.split("\t", 1)
        received, sent = (part.strip() for part in network_io.split("/", 1))
        records.append({
            "service": service,
            "container": container,
            "received_bytes": parse_byte_size(received),
            "sent_bytes": parse_byte_size(sent),
        })
    return records


def collect_container_network_metrics(
    compose_file: Path, services: list[str]
) -> tuple[list[dict], list[str]]:
    traffic_services = [
        service for service in services
        if service in NETWORK_SERVICES
        or service.startswith(("super_node_", "supernode_", "super-node-"))
    ]
    records = []
    errors = []
    skipped_services = []
    for service in traffic_services:
        ids = compose(compose_file, "ps", "-q", service, check=False).stdout.split()
        if not ids:
            skipped_services.append(service)
            continue
        result = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.NetIO}}", *ids],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            errors.append(f"Could not read Docker network stats for {service}: {result.stderr.strip()}")
            continue
        try:
            records.extend(parse_docker_stats(result.stdout, service))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise RuntimeError("; ".join(errors))
    if not records:
        detail = f" No running containers for: {', '.join(skipped_services)}." if skipped_services else ""
        raise RuntimeError(f"No network stats collected from recognized Flower/M4ML traffic services.{detail}")
    return records, skipped_services


def summarize_container_network_metrics(
    records: list[dict], skipped_services: list[str] | None = None
) -> dict:
    received = sum(record["received_bytes"] for record in records)
    sent = sum(record["sent_bytes"] for record in records)
    return {
        "source": "Docker container network counters",
        "units": "bytes",
        "measurement": "Cumulative container network I/O; total_bytes is the sum of egress counters.",
        "incoming_bytes": received,
        "outgoing_bytes": sent,
        "total_bytes": sent,
        "containers": records,
        "skipped_services": skipped_services or [],
    }


def collect(compose_file: Path, output_dir: Path, started_at: float) -> int:
    output_dir.mkdir(parents=True, exist_ok=False)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir()
    errors: list[str] = []
    compose_copy = output_dir / "compose.yaml"
    compose_copy.write_bytes(compose_file.read_bytes())

    config = compose(compose_file, "config")
    (output_dir / "compose.config.yaml").write_text(config.stdout, encoding="utf-8")
    ps = compose(compose_file, "ps", "--all", check=False)
    (logs_dir / "containers.txt").write_text(ps.stdout + ps.stderr, encoding="utf-8")

    services = compose(compose_file, "config", "--services").stdout.splitlines()
    training_completed = None
    for service in services:
        result = compose(compose_file, "logs", "--no-color", "--timestamps", service, check=False)
        (logs_dir / f"{service}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            errors.append(f"Could not collect logs for {service}: {result.stderr.strip()}")

    superlink_log = logs_dir / "superlink.log"
    if "superlink" in services and superlink_log.exists():
        parsed = parse_superlink_log(superlink_log.read_text(encoding="utf-8", errors="replace"))
        training_completed = parsed["finished_rounds"] is not None
        if not training_completed:
            errors.append("No Flower run-completion summary found in the SuperLink log.")
        write_metrics_csv(parsed["rounds"], output_dir / "metrics.csv")
        (output_dir / "training_summary.json").write_text(
            json.dumps({k: v for k, v in parsed.items() if k != "rounds"}, indent=2),
            encoding="utf-8",
        )

    ended_at = time.time()
    compose_text = compose_file.read_text(encoding="utf-8")
    if "prometheus_flower.yml" in compose_text:
        try:
            prometheus_rows, communication_summary = collect_prometheus_metrics(
                services, started_at, ended_at
            )
        except RuntimeError as exc:
            errors.append(f"Prometheus Flower communication metrics unavailable: {exc}")
            traffic_metrics_status = "unavailable"
        else:
            traffic_metrics_status = "collected"
            (output_dir / "communication_summary.json").write_text(
                json.dumps(communication_summary, indent=2), encoding="utf-8"
            )
            with (output_dir / "prometheus.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(
                    fh, fieldnames=["timestamp", "metric", "labels", "value_bytes"]
                )
                writer.writeheader()
                writer.writerows(prometheus_rows)
    else:
        traffic_metrics_status = "collected"
        try:
            network_metrics, skipped_services = collect_container_network_metrics(
                compose_file, services
            )
        except RuntimeError as exc:
            errors.append(f"Container traffic metrics unavailable: {exc}")
            traffic_metrics_status = "unavailable"
        else:
            (output_dir / "network_summary.json").write_text(
                json.dumps(
                    summarize_container_network_metrics(network_metrics, skipped_services),
                    indent=2,
                ),
                encoding="utf-8",
            )
            with (output_dir / "network_stats.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(
                    fh, fieldnames=["service", "container", "received_bytes", "sent_bytes"]
                )
                writer.writeheader()
                writer.writerows(network_metrics)

    status = {
        "status": "collected" if not errors else "partial",
        "training_completed": training_completed,
        "started_at": datetime.fromtimestamp(started_at, timezone.utc).isoformat(),
        "collected_at": datetime.fromtimestamp(ended_at, timezone.utc).isoformat(),
        "compose_file": str(compose_file),
        "output_dir": str(output_dir),
        "traffic_metrics": traffic_metrics_status,
        "errors": errors,
    }
    (output_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Results saved to {output_dir}")
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1 if errors else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose-file", type=Path, default=DEFAULT_COMPOSE)
    parser.add_argument("--output", type=Path, default=default_output_dir())
    parser.add_argument(
        "--start-time",
        required=True,
        type=parse_timestamp,
        help="Run start as Unix seconds or timezone-qualified ISO-8601",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    compose_file = args.compose_file.resolve()
    output_dir = args.output if args.output.is_absolute() else ROOT / args.output
    output_dir = output_dir.resolve()
    if not compose_file.is_file():
        sys.exit(f"Compose file not found: {compose_file}")
    if args.start_time > time.time():
        sys.exit("--start-time cannot be in the future")
    try:
        return collect(compose_file, output_dir, args.start_time)
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
