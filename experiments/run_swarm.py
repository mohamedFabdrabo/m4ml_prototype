#!/usr/bin/env python3
"""Deploy a new Swarm stack and collect Flower and per-node network results."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .run_compose import (
        ANSI, EXIT, ROOT, ROUND_PROGRESS, command, parse_training, positive,
        prepare_output_directory, report_progress, summarize_network, traffic_service,
    )
else:
    from run_compose import (
        ANSI, EXIT, ROOT, ROUND_PROGRESS, command, parse_training, positive,
        prepare_output_directory, report_progress, summarize_network, traffic_service,
    )

SAMPLER_SOURCE = Path(__file__).with_name("swarm_network_sampler.py")
AVAILABLE = re.compile(r"configure_train:\s*Sampled\s+\d+\s+nodes\s+\(out of\s+(\d+)\)")
AGGREGATE = re.compile(r"aggregate_(train|evaluate):\s*Received\s+(\d+)\s+results?\s+and\s+(\d+)\s+failures?")


def docker(*args: str, check: bool = True, timeout: float = 30):
    return command(["docker", *args], check=check, timeout=timeout)


def configured_services(path: Path) -> list[str]:
    result = docker("compose", "-f", str(path), "config", "--services")
    services = result.stdout.splitlines()
    if "superlink" not in services:
        raise RuntimeError("Stack must define a superlink service.")
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) for name in services):
        raise RuntimeError("Stack contains a service name that cannot be staged safely.")
    return services


def validate_nodes(nodes: list[str]) -> None:
    if len(set(nodes)) != len(nodes):
        raise RuntimeError("Sampler node names must be unique.")
    for node in nodes:
        result = docker("node", "inspect", node, "--format", "{{json .}}")
        info = json.loads(result.stdout)
        if info["Description"]["Hostname"] != node:
            raise RuntimeError(f"Use the exact Swarm hostname for node {node}.")
        if info["Status"]["State"] != "ready" or info["Spec"]["Availability"] != "active":
            raise RuntimeError(f"Swarm node {node} is not Ready and Active.")


def start_sampler(name: str, node: str, stack: str, services: list[str],
                  image: str, interval: float) -> None:
    docker(
        "service", "create", "--detach", "--no-resolve-image",
        "--name", name, "--constraint", f"node.hostname=={node}",
        "--restart-condition", "none",
        "--mount", "type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock,readonly",
        "--env", "NVIDIA_VISIBLE_DEVICES=void",
        "--env", f"SAMPLER_NODE={node}", "--env", f"SAMPLER_STACK={stack}",
        "--env", f"SAMPLER_SERVICES={json.dumps(services)}",
        "--env", f"SAMPLER_INTERVAL={interval}",
        image, "python", "-u", "-c", SAMPLER_SOURCE.read_text(encoding="utf-8"),
    )


def sampler_log(name: str):
    return docker("service", "logs", "--raw", name, check=False, timeout=30)


def capture_result(operation, *args, **kwargs) -> subprocess.CompletedProcess[str]:
    try:
        return operation(*args, **kwargs)
    except (RuntimeError, OSError) as exc:
        timeout = exc.__cause__
        stdout = stderr = ""
        if isinstance(timeout, subprocess.TimeoutExpired):
            def text(value):
                return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""

            stdout = text(timeout.stdout)
            stderr = text(timeout.stderr)
        return subprocess.CompletedProcess(args, 1, stdout, f"{stderr}\n{exc}".strip())


def wait_for_samplers(samplers: dict[str, str], deadline: float) -> None:
    waiting = dict(samplers)
    while waiting and time.monotonic() < deadline:
        for node, name in list(waiting.items()):
            result = sampler_log(name)
            if result.returncode:
                continue
            for line in result.stdout.splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("kind") == "ready" and event.get("node") == node:
                    del waiting[node]
                    break
        if waiting:
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    if waiting:
        details = []
        for node, name in waiting.items():
            ps = docker("service", "ps", "--no-trunc", name, check=False)
            logs = sampler_log(name)
            details.append(f"{node}: {ps.stdout.strip()} {ps.stderr.strip()} {logs.stderr.strip()}")
        raise RuntimeError("Samplers did not become ready: " + "; ".join(details))


def parse_sampler_logs(node: str, text: str, services: list[str]) -> tuple[list[dict], set[str], bool]:
    samples: list[dict] = []
    errors: set[str] = set()
    ready = False
    expected = set(services)
    for line in text.splitlines():
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or event.get("node") != node:
                raise ValueError("unexpected node or event")
            kind = event.get("kind")
            if kind == "ready":
                ready = True
            elif kind == "error":
                errors.add(f"{node}: {event['message']}")
            elif kind == "sample":
                if event["service"] not in expected:
                    raise ValueError("unexpected service")
                sample = {key: event[key] for key in (
                    "timestamp", "service", "container_id", "container",
                    "received_bytes", "sent_bytes", "node",
                )}
                if not isinstance(sample["timestamp"], (int, float)):
                    raise ValueError("invalid timestamp")
                if not all(isinstance(sample[key], int) and sample[key] >= 0
                           for key in ("received_bytes", "sent_bytes")):
                    raise ValueError("invalid counters")
                samples.append(sample)
            else:
                raise ValueError("unknown event kind")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            errors.add(f"{node}: invalid sampler log: {exc}: {line[:200]}")
    return samples, errors, ready


def participation(text: str, expected_clients: int, expected_rounds: int | None) -> dict:
    available = [int(value) for value in AVAILABLE.findall(ANSI.sub("", text))]
    verified = (
        expected_clients > 0 and expected_rounds is not None
        and len(available) == expected_rounds
        and all(count == expected_clients for count in available)
    )
    return {
        "expected_clients": expected_clients,
        "available_clients_per_train_round": available,
        "all_clients_available_each_round": verified,
        "scope": "Flower configure_train reported availability, not that every client trained each round.",
    }


def aggregation_failures(text: str) -> list[dict]:
    failures = []
    current_round = None
    for line in ANSI.sub("", text).splitlines():
        round_match = ROUND_PROGRESS.search(line)
        if round_match:
            current_round = int(round_match.group(1))
        match = AGGREGATE.search(line)
        if match and int(match.group(3)):
            failures.append({
                "round": current_round, "phase": match.group(1),
                "results": int(match.group(2)), "failures": int(match.group(3)),
            })
    return failures


def staged_override(services: list[str], replicas: int) -> str:
    delayed = [name for name in services if name in {"superlink", "monitor"}
               or name.startswith(("super_node_", "supernode_", "super-node-"))]
    return "version: '3.8'\nservices:\n" + "".join(
        f"  {name}:\n    deploy:\n      replicas: {replicas}\n" for name in delayed
    )


def validate_staged_services(path: Path, services: list[str]) -> None:
    config = json.loads(docker("compose", "-f", str(path), "config", "--format", "json").stdout)
    delayed = [name for name in services if name in {"superlink", "monitor"}
               or name.startswith(("super_node_", "supernode_", "super-node-"))]
    for name in delayed:
        deploy = config["services"][name].get("deploy") or {}
        if deploy.get("mode", "replicated") != "replicated" or deploy.get("replicas", 1) != 1:
            raise RuntimeError(f"Staged service {name} must have exactly one replicated task.")


def wait_for_toxics(stack: str, deadline: float) -> None:
    name = f"{stack}_toxiproxy_side_car"
    last_state = ""
    while time.monotonic() < deadline:
        result = docker("service", "ps", name, "--no-trunc", "--format", "{{.CurrentState}} {{.Error}}",
                        check=False)
        if result.returncode == 0:
            states = result.stdout.splitlines()
            last_state = states[0] if states else "no task yet"
            if states and states[0].startswith("Complete"):
                return
        else:
            last_state = result.stderr.strip()
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    logs = docker("service", "logs", "--tail", "20", name, check=False)
    raise RuntimeError(f"Toxic profile was not loaded before timeout: {last_state}; "
                       f"{logs.stdout.strip()} {logs.stderr.strip()}")


def collect(path: Path, config: str, output: Path, stack: str, services: list[str],
            samplers: dict[str, str], interval: float, started: float,
            sampled_until: float, initial_errors: list[str], *,
            summary_only: bool = False) -> tuple[bool, list[str]]:
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    errors = list(initial_errors)
    status_path = output / "status.json"
    status_path.write_text(json.dumps({
        "status": "partial",
        "training_completed": None,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "compose_file": str(path),
        "stack": stack,
        "service_log_scope": "superlink_only" if summary_only else "all",
        "traffic_metrics": "unavailable",
        "errors": ["Result collection did not finish."],
    }, indent=2) + "\n", encoding="utf-8")
    (output / "compose.yaml").write_bytes(path.read_bytes())
    (output / "compose.config.yaml").write_text(config, encoding="utf-8")
    ps = capture_result(docker, "stack", "ps", stack, "--no-trunc", check=False)
    (logs / "containers.txt").write_text(ps.stdout + ps.stderr, encoding="utf-8")
    if ps.returncode:
        errors.append(f"Could not collect stack tasks: {ps.stderr.strip() or f'exit code {ps.returncode}'}")
    ps_json = capture_result(docker, "stack", "ps", stack, "--no-trunc", "--format", "{{json .}}", check=False)
    if ps_json.returncode:
        errors.append(f"Could not verify task placement: {ps_json.stderr.strip() or f'exit code {ps_json.returncode}'}")
    else:
        try:
            for line in ps_json.stdout.splitlines():
                task = json.loads(line)
                if task["Node"] and task["Node"] not in samplers:
                    errors.append(f"Task {task['Name']} ran on unsampled node {task['Node']}.")
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f"Could not parse stack task placement: {exc}")

    def collect_service(service: str) -> None:
        result = capture_result(docker, "service", "logs", "--timestamps",
                                f"{stack}_{service}", check=False, timeout=60)
        (logs / f"{service}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            errors.append(f"Could not collect {service} logs: {result.stderr.strip() or f'exit code {result.returncode}'}")
        if service.startswith(("super_node_", "supernode_", "super-node-")):
            for line in result.stdout.splitlines():
                if "[M4ML] Client train task failed" in line or "[M4ML] Client evaluate task failed" in line:
                    errors.append(f"{service}: {ANSI.sub('', line)}")

    collect_service("superlink")

    samples: list[dict] = []
    sampler_errors: set[str] = set()
    for node, name in samplers.items():
        result = capture_result(sampler_log, name)
        (logs / f"sampler_{node}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            sampler_errors.add(f"{node}: could not collect sampler logs: "
                               f"{result.stderr.strip() or f'exit code {result.returncode}'}")
        node_samples, node_errors, ready = parse_sampler_logs(node, result.stdout, services)
        samples.extend(sample for sample in node_samples if sample["timestamp"] <= sampled_until)
        sampler_errors.update(node_errors)
        if not ready:
            sampler_errors.add(f"{node}: sampler readiness marker missing")
        state = capture_result(docker, "service", "ps", name, "--format", "{{.CurrentState}}", check=False)
        if state.returncode or not state.stdout.splitlines() or not state.stdout.splitlines()[0].startswith("Running"):
            sampler_errors.add(f"{node}: sampler was not running at collection: {state.stderr.strip()} {state.stdout.strip()}")

    superlink_text = (logs / "superlink.log").read_text(encoding="utf-8", errors="replace")
    training = parse_training(superlink_text)
    rows = training.pop("rounds")
    client_count = sum(service.startswith(("super_node_", "supernode_", "super-node-"))
                       for service in services)
    training["participation"] = participation(superlink_text, client_count, training["configured_rounds"])
    training["aggregation_failures"] = aggregation_failures(superlink_text)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "round", "elapsed_s", "train_loss", "eval_loss", "eval_acc",
            "global_eval_loss", "global_eval_acc",
        ], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "training_summary.json").write_text(json.dumps(training, indent=2) + "\n", encoding="utf-8")
    for failure in training["serverapp_errors"]:
        errors.append(f"Flower ServerApp: {failure}")
    if training["finished_rounds"] is None:
        errors.append("Flower completion and all configured rounds could not be verified.")
    if not training["participation"]["all_clients_available_each_round"]:
        errors.append("Expected client availability in every training round could not be verified.")
    if training["aggregation_failures"]:
        errors.append("Flower reported failed client replies during aggregation; inspect training_summary.json.")
    traffic_services = [service for service in services if traffic_service(service)]
    network = summarize_network(samples, traffic_services, sampled_until, interval, sampler_errors)
    network["sampling_nodes"] = list(samplers)
    network["limitations"] += (
        " Samplers run on the listed nodes and stream their own logs to the manager, "
        "adding CPU and network overhead. Host clocks must be synchronized."
    )
    with (output / "network_stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "timestamp", "service", "container_id", "container", "received_bytes", "sent_bytes", "node",
        ])
        writer.writeheader()
        writer.writerows(samples)
    (output / "network_summary.json").write_text(json.dumps(network, indent=2) + "\n", encoding="utf-8")
    incomplete_network = bool(network["missing_services"] or network["counter_reset_container_ids"] or sampler_errors)
    if incomplete_network:
        errors.append("Network sampling incomplete; inspect network_summary.json.")
    if not summary_only:
        for service in services:
            if service != "superlink":
                collect_service(service)
    status = {
        "status": "partial" if errors else "collected",
        "training_completed": training["finished_rounds"] is not None,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "compose_file": str(path),
        "stack": stack,
        "service_log_scope": "superlink_only" if summary_only else "all",
        "traffic_metrics": "partial" if incomplete_network else "sampled_lower_bounds",
        "errors": errors,
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return not errors, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--compose-file", required=True, type=Path)
    parser.add_argument("--stack-name", default="minst")
    parser.add_argument("--nodes", nargs="+", required=True, help="exact hostnames of every node that may run stack tasks")
    parser.add_argument("--sampler-image", default="node:v2.0", help="Python 3 image available locally on every sampler node")
    parser.add_argument("--summary-only", action="store_true",
                        help="skip non-SuperLink service logs; retain summaries, SuperLink and sampler logs")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("results/runs/manual"))
    parser.add_argument("--timeout-seconds", type=positive, default=14400)
    parser.add_argument("--sample-interval-seconds", type=positive, default=1.0)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.stack_name):
        parser.error("stack name must contain only letters, digits, hyphens and underscores")
    path = (ROOT / args.compose_file.expanduser()).resolve()
    if not path.is_file():
        parser.error(f"Stack file not found: {path}")
    config = docker("stack", "config", "-c", str(path)).stdout
    services = configured_services(path)
    validate_staged_services(path, services)
    existing = docker("stack", "ls", "--format", "{{.Name}}").stdout.splitlines()
    if args.stack_name in existing:
        raise RuntimeError(f"Stack {args.stack_name} already exists; stop it yourself before starting a new run.")
    validate_nodes(args.nodes)
    output_dir = (ROOT / args.output_dir.expanduser()).resolve()
    prepare_output_directory(output_dir)
    started = time.time()
    deadline = time.monotonic() + args.timeout_seconds
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output = output_dir / run_id
    samplers: dict[str, str] = {}
    errors: list[str] = []
    stack_started = False
    collected = False
    try:
        print("Starting node-local Docker socket samplers.", flush=True)
        suffix = uuid.uuid4().hex[:12]
        for index, node in enumerate(args.nodes):
            name = f"m4ml-sampler-{suffix}-{index}"
            start_sampler(name, node, args.stack_name, services, args.sampler_image, args.sample_interval_seconds)
            samplers[node] = name
        wait_for_samplers(samplers, min(deadline, time.monotonic() + 120))
        stack_started = True
        print(f"Deploying stack {args.stack_name}; results: {output}", flush=True)
        if "toxiproxy_side_car" in services:
            with tempfile.TemporaryDirectory(prefix="m4ml-swarm-") as directory:
                override = Path(directory) / "staged.yaml"
                override.write_text(staged_override(services, 0), encoding="utf-8")
                docker("stack", "deploy", "--resolve-image", "never", "-c", str(path),
                       "-c", str(override), args.stack_name,
                       timeout=max(0.1, deadline - time.monotonic()))
                wait_for_toxics(args.stack_name, min(deadline, time.monotonic() + 120))
                override.write_text(staged_override(services, 1), encoding="utf-8")
                docker("stack", "deploy", "--resolve-image", "never", "-c", str(path),
                       "-c", str(override), args.stack_name,
                       timeout=max(0.1, deadline - time.monotonic()))
        else:
            docker("stack", "deploy", "--resolve-image", "never", "-c", str(path), args.stack_name,
                   timeout=max(0.1, deadline - time.monotonic()))
        next_progress = time.monotonic() + 30
        last_poll_error = None
        while time.monotonic() < deadline:
            result = capture_result(docker, "service", "logs", f"{args.stack_name}_superlink", check=False,
                                    timeout=min(30, max(0.1, deadline - time.monotonic())))
            matches = EXIT.findall(result.stdout)
            if matches:
                if int(matches[-1]) != 0:
                    errors.append(f"Flower run CLI exited with code {matches[-1]}.")
                break
            if result.returncode:
                message = result.stderr.strip() or f"exit code {result.returncode}"
                if message != last_poll_error:
                    print(f"WARNING: Could not read Flower logs; retrying: {message}", file=sys.stderr, flush=True)
                    last_poll_error = message
            else:
                last_poll_error = None
            if time.monotonic() >= next_progress:
                report_progress(result.stdout, time.monotonic() - (deadline - args.timeout_seconds))
                next_progress = time.monotonic() + 30
            time.sleep(min(5, max(0, deadline - time.monotonic())))
        else:
            errors.append(f"Timed out after {args.timeout_seconds:g} seconds.")
            if last_poll_error:
                errors.append(f"Last Flower log polling error: {last_poll_error}")
    except (RuntimeError, OSError, KeyboardInterrupt) as exc:
        errors.append("Interrupted." if isinstance(exc, KeyboardInterrupt) else str(exc))
    finally:
        sampled_until = time.time()
        try:
            if stack_started:
                collected, errors = collect(path, config, output, args.stack_name, services, samplers,
                                            args.sample_interval_seconds, started, sampled_until, errors,
                                            summary_only=args.summary_only)
        except (RuntimeError, OSError, ValueError, KeyboardInterrupt) as exc:
            errors.append("Result collection interrupted." if isinstance(exc, KeyboardInterrupt)
                          else f"Result collection failed: {exc}")
        finally:
            if stack_started:
                try:
                    result = docker("stack", "rm", args.stack_name, check=False)
                    if result.returncode:
                        errors.append(f"Stack cleanup failed: {result.stderr.strip()}")
                except (RuntimeError, OSError) as exc:
                    errors.append(f"Stack cleanup failed: {exc}")
            for node, name in samplers.items():
                try:
                    result = docker("service", "rm", name, check=False)
                    if result.returncode:
                        errors.append(f"Sampler cleanup failed on {node}: {result.stderr.strip()}")
                except (RuntimeError, OSError) as exc:
                    errors.append(f"Sampler cleanup failed on {node}: {exc}")
            status_path = output / "status.json"
            if status_path.exists() and errors:
                status = json.loads(status_path.read_text(encoding="utf-8"))
                status["status"] = "partial"
                status["errors"] = errors
                status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
            if uid and gid and output.exists():
                for item in [output, *output.rglob("*")]:
                    os.chown(item, int(uid), int(gid))
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if output.exists():
        print(f"Results saved to {output}")
    return 0 if collected and not errors else 1


if __name__ == "__main__":
    try:
        def interrupt(_signum: int, _frame: object) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        sys.exit(main())
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
