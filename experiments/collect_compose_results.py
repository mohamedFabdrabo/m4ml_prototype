#!/usr/bin/env python3
"""Collect logs and Toxiproxy metrics from a completed Compose run."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .run_experiments import export_prometheus, parse_superlink_log, write_metrics_csv
else:
    from run_experiments import export_prometheus, parse_superlink_log, write_metrics_csv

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


def summarize_network_metrics(path: Path) -> list[dict]:
    series: dict[tuple[str, str], list[tuple[float, float]]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = row["metric"], row["labels"]
            series.setdefault(key, []).append((float(row["timestamp"]), float(row["value_bytes"])))

    summary = []
    for (metric, labels), values in sorted(series.items()):
        values.sort()
        transferred = 0.0
        for (_, previous), (_, current) in zip(values, values[1:]):
            transferred += current - previous if current >= previous else current
        summary.append({
            "metric": metric,
            "labels": json.loads(labels),
            "samples": len(values),
            "start_cumulative_bytes": values[0][1],
            "end_cumulative_bytes": values[-1][1],
            "transferred_bytes": transferred,
        })
    return summary


def collect(compose_file: Path, output_dir: Path, started_at: float, prometheus_url: str,
            step_s: int) -> int:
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
    prometheus_error = None
    if "prometheus" in services:
        prometheus_error = export_prometheus(prometheus_url, started_at, ended_at, step_s, output_dir)
        if prometheus_error:
            errors.append(f"Prometheus export failed: {prometheus_error}")
        else:
            with (output_dir / "prometheus.csv").open(newline="", encoding="utf-8") as fh:
                prometheus_rows = sum(1 for _ in csv.DictReader(fh))
            if not prometheus_rows:
                errors.append("Prometheus returned no Toxiproxy byte-counter samples for this time range.")
            else:
                network_summary = summarize_network_metrics(output_dir / "prometheus.csv")
                (output_dir / "network_summary.json").write_text(
                    json.dumps(network_summary, indent=2), encoding="utf-8"
                )

    status = {
        "status": "collected" if not errors else "partial",
        "training_completed": training_completed,
        "started_at": datetime.fromtimestamp(started_at, timezone.utc).isoformat(),
        "collected_at": datetime.fromtimestamp(ended_at, timezone.utc).isoformat(),
        "compose_file": str(compose_file),
        "prometheus_url": prometheus_url if "prometheus" in services else None,
        "prometheus_step_s": step_s if "prometheus" in services else None,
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
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090")
    parser.add_argument("--step", type=int, default=5, help="Prometheus query step in seconds")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    compose_file = args.compose_file.resolve()
    output_dir = args.output if args.output.is_absolute() else ROOT / args.output
    output_dir = output_dir.resolve()
    if not compose_file.is_file():
        sys.exit(f"Compose file not found: {compose_file}")
    if args.step <= 0:
        sys.exit("--step must be greater than zero")
    if args.start_time > time.time():
        sys.exit("--start-time cannot be in the future")
    try:
        return collect(compose_file, output_dir, args.start_time, args.prometheus_url, args.step)
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
