#!/usr/bin/env python3
"""Sample a Swarm stack's local container network counters on one node."""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import time


class DockerConnection(http.client.HTTPConnection):
    def __init__(self) -> None:
        super().__init__("localhost", timeout=5)

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect("/var/run/docker.sock")


def docker_get(path: str) -> object:
    connection = DockerConnection()
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"Docker {path}: HTTP {response.status}: {body.decode(errors='replace')}")
        return json.loads(body)
    finally:
        connection.close()


def emit(kind: str, **fields: object) -> None:
    print(json.dumps({"kind": kind, "node": os.environ["SAMPLER_NODE"], **fields}), flush=True)


def sample(stack: str, services: set[str]) -> None:
    containers = docker_get("/v1.41/containers/json?all=1")
    if not isinstance(containers, list):
        raise ValueError("Docker returned an invalid container listing")
    prefix = f"{stack}_"
    for container in containers:
        labels = container.get("Labels") or {}
        service_name = labels.get("com.docker.swarm.service.name", "")
        if not service_name.startswith(prefix):
            continue
        service = service_name[len(prefix):]
        if service not in services or container.get("State") != "running":
            continue
        container_id = container["Id"]
        try:
            stats = docker_get(f"/v1.41/containers/{container_id}/stats?stream=false&one-shot=true")
            networks = stats.get("networks")
            if not isinstance(networks, dict) or not networks:
                # Containers shutting down report no counters; the last good sample is kept, and
                # services never sampled are still reported through missing_services.
                continue
            emit(
                "sample", timestamp=time.time(), service=service,
                container_id=container_id,
                container=(container.get("Names") or [container_id])[0].lstrip("/"),
                received_bytes=sum(int(v["rx_bytes"]) for v in networks.values()),
                sent_bytes=sum(int(v["tx_bytes"]) for v in networks.values()),
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            emit("error", message=f"{service} ({container_id[:12]}): {exc}")


def main() -> None:
    stack = os.environ["SAMPLER_STACK"]
    services = set(json.loads(os.environ["SAMPLER_SERVICES"]))
    interval = float(os.environ["SAMPLER_INTERVAL"])
    docker_get("/v1.41/version")
    emit("ready")
    while True:
        try:
            sample(stack, services)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            emit("error", message=str(exc))
        time.sleep(interval)


if __name__ == "__main__":
    main()
