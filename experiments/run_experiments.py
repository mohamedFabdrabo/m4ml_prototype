#!/usr/bin/env python3
"""MatchFL evaluation runner.

Turns one experiment condition (or the whole paper matrix) into generated
Docker Compose files modelled on deploy/compose/*. By default, it only prepares
the run files; pass --run to start them, wait for the Flower run, collect
logs/metrics and tear the run down again.

Examples:
  python experiments/run_experiments.py --experiment scalability --list
  python experiments/run_experiments.py --dataset mnist --clients 10 \
      --algorithm fedprox --system flower
  python experiments/run_experiments.py --experiment non_iid --dataset mnist --run
  python experiments/run_experiments.py --experiment all
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("experiments.yaml")

ALGORITHMS = ("fedprox", "fedbn")
SYSTEMS = ("flower", "matchfl")
PARTITIONS = ("iid", "dirichlet", "powerlaw")
NETWORK = "flwr-network"
BASELINE_MOUNT = "/flower/baselines/fedprox"
ALGO_LABEL = {"fedprox": "FedProx", "fedbn": "FedBN"}

# --------------------------------------------------------------------------- #
# Configuration and case expansion
# --------------------------------------------------------------------------- #


def load_config(path: Path) -> dict:
    with open(path, encoding="utf8") as fh:
        return yaml.safe_load(fh)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--experiment", help="scalability | stragglers | non_iid | heterogeneous | all "
                                        "(label for single runs; default adhoc)")
    p.add_argument("--dataset", choices=["mnist", "cifar100"])
    p.add_argument("--clients", type=int)
    p.add_argument("--algorithm", choices=ALGORITHMS)
    p.add_argument("--system", choices=SYSTEMS)
    p.add_argument("--partition", choices=PARTITIONS)
    p.add_argument("--alpha", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--rounds", type=int)
    p.add_argument("--straggler-fraction", type=float)
    p.add_argument("--proxy", action="store_true", help="route a client share through Toxiproxy")
    p.add_argument("--bandwidth-kbps", type=float)
    p.add_argument("--latency-ms", type=float)
    p.add_argument("--jitter-ms", type=float)
    p.add_argument("--proxy-client-fraction", type=float)
    p.add_argument("--servers", help="comma-separated server names from the config to use")
    p.add_argument("--results-root", type=Path)
    p.add_argument("--run-name", help="suffix appended to the run id")
    p.add_argument("--timeout", type=float, help="minutes per run")
    p.add_argument("--target-accuracy", type=float, help="report rounds/time to this accuracy")
    p.add_argument("--list", action="store_true", help="print the cases and exit")
    execution = p.add_mutually_exclusive_group()
    execution.add_argument("--run", action="store_true",
                           help="start generated Compose files (default is generation-only)")
    execution.add_argument("--dry-run", action="store_true",
                           help="deprecated; generation-only is now the default")
    return p.parse_args(argv)


def apply_cli_to_config(cfg: dict, args: argparse.Namespace) -> dict:
    if args.results_root:
        cfg["results_root"] = str(args.results_root)
    if args.timeout:
        cfg["timeout_minutes"] = args.timeout
    if args.servers:
        wanted = [s.strip() for s in args.servers.split(",") if s.strip()]
        by_name = {s["name"]: s for s in cfg["servers"]}
        missing = [w for w in wanted if w not in by_name]
        if missing:
            sys.exit(f"unknown server(s) in --servers: {missing}")
        cfg["servers"] = [by_name[w] for w in wanted]
    px = cfg["proxy"]
    if args.proxy:
        px["enabled"] = True
    for key, val in (("bandwidth_kbps", args.bandwidth_kbps), ("latency_ms", args.latency_ms),
                     ("jitter_ms", args.jitter_ms), ("client_fraction", args.proxy_client_fraction)):
        if val is not None:
            px[key] = val
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.rounds is not None:
        cfg["training"]["rounds"] = args.rounds
    return cfg


def make_case(cfg: dict, experiment: str, dataset: str, clients: int, algorithm: str, system: str,
              partition: str, alpha: float | None, straggler_fraction: float,
              proxy: dict | None = None) -> dict:
    proxy = dict(cfg["proxy"], **(proxy or {}))
    if partition != "dirichlet":
        alpha = None
    case = {
        "experiment": experiment,
        "dataset": dataset,
        "clients": int(clients),
        "algorithm": algorithm,
        "system": system,
        "partition": partition,
        "alpha": alpha,
        "straggler_fraction": float(straggler_fraction),
        "rounds": int(cfg["training"]["rounds"]),
        "seed": int(cfg["training"]["seed"]),
        "proxy": proxy if proxy.get("enabled") else {"enabled": False},
    }
    case["name"] = case_name(case)
    return case


def case_name(case: dict) -> str:
    parts = [case["dataset"], f"c{case['clients']}", case["algorithm"], case["system"], case["partition"]]
    if case["alpha"] is not None:
        parts.append(f"a{case['alpha']:g}")
    if case["straggler_fraction"] > 0:
        parts.append(f"s{case['straggler_fraction']:g}")
    if case["proxy"]["enabled"]:
        parts.append("proxy")
    return "_".join(parts)


def expand_experiment(cfg: dict, name: str) -> list[dict]:
    spec = cfg["experiments"][name]
    partition = spec.get("partition", cfg["partition"]["mode"])
    alphas = spec.get("alpha", [cfg["partition"]["alpha"]]) if partition == "dirichlet" else [None]
    fractions = spec.get("straggler_fraction", [cfg["stragglers"]["fraction"]])
    proxy = spec.get("proxy")
    cases = []
    for dataset, counts in spec["dataset_clients"].items():
        for clients in counts:
            for algorithm in ALGORITHMS:
                for system in SYSTEMS:
                    for alpha in alphas:
                        for frac in fractions:
                            cases.append(make_case(cfg, name, dataset, clients, algorithm, system,
                                                   partition, alpha, frac, proxy))
    return cases


def select_cases(cfg: dict, args: argparse.Namespace) -> list[dict]:
    single = all(v is not None for v in (args.dataset, args.clients, args.algorithm, args.system))
    if single:
        experiment = args.experiment or "adhoc"
        if experiment == "all":
            sys.exit("--experiment all cannot be combined with a fully specified single case")
        partition = args.partition or cfg["partition"]["mode"]
        alpha = args.alpha if args.alpha is not None else cfg["partition"]["alpha"]
        frac = args.straggler_fraction if args.straggler_fraction is not None else cfg["stragglers"]["fraction"]
        return [make_case(cfg, experiment, args.dataset, args.clients, args.algorithm, args.system,
                          partition, alpha, frac)]

    if not args.experiment:
        sys.exit("give --experiment (or 'all'), or a full single case: "
                 "--dataset --clients --algorithm --system")
    names = list(cfg["experiments"]) if args.experiment == "all" else [args.experiment]
    unknown = [n for n in names if n not in cfg["experiments"]]
    if unknown:
        sys.exit(f"unknown experiment(s): {unknown}; known: {list(cfg['experiments'])}")

    cases = [c for n in names for c in expand_experiment(cfg, n)]
    filters = {"dataset": args.dataset, "clients": args.clients, "algorithm": args.algorithm,
               "system": args.system, "alpha": args.alpha, "straggler_fraction": args.straggler_fraction}
    for key, val in filters.items():
        if val is not None:
            cases = [c for c in cases if c[key] == val]
    if args.proxy or args.partition:
        for c in cases:
            if args.partition:
                c["partition"] = args.partition
                if args.partition != "dirichlet":
                    c["alpha"] = None
            if args.proxy:
                c["proxy"] = dict(cfg["proxy"], enabled=True)
            c["name"] = case_name(c)
    return cases


# --------------------------------------------------------------------------- #
# Validation and planning
# --------------------------------------------------------------------------- #


def is_local(server: dict) -> bool:
    return server.get("context") in (None, "", "default") and not server.get("repo_root")


def compose_relative_path(target: Path, compose_dir: Path) -> str:
    try:
        return Path(os.path.relpath(target, compose_dir)).as_posix()
    except ValueError:
        return str(target)


def host_path(server: dict, rel: str, compose_dir: Path) -> str:
    """Return a server-side path without embedding this checkout's location."""
    path = Path(rel)
    if path.is_absolute():
        try:
            rel = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return str(path)
    if server.get("repo_root"):
        return str(PurePosixPath(server["repo_root"]) / PurePosixPath(rel))
    target = (ROOT / rel).resolve()
    return compose_relative_path(target, compose_dir)


def effective_alpha(cfg: dict, case: dict) -> tuple[float | None, str | None]:
    """Return the alpha written to the Flower config and a problem text if unsupported."""
    if case["partition"] == "iid":
        return float(cfg["partition"]["iid_alpha"]), None
    if case["partition"] == "powerlaw":
        return None, None
    alpha = case["alpha"]
    if alpha is None:
        return None, "dirichlet partition requires an alpha"
    if alpha > 0:
        return float(alpha), None
    sub = cfg["partition"].get("alpha_zero_substitute")
    if sub is None:
        return None, ("alpha=0 is not supported by the app's Dirichlet partitioner (all-zero "
                      "distribution); set partition.alpha_zero_substitute to run it explicitly")
    return float(sub), None


def plan_servers(cfg: dict, clients: int) -> list[tuple[dict, list[int]]]:
    """Assign globally unique client ids to servers, at most max_clients_per_server each."""
    cap = int(cfg["max_clients_per_server"])
    needed = max(1, math.ceil(clients / cap))
    servers = cfg["servers"][:needed]
    if len(servers) < needed:
        return []
    base, extra = divmod(clients, needed)
    plan, next_id = [], 0
    for i, server in enumerate(servers):
        n = base + (1 if i < extra else 0)
        plan.append((server, list(range(next_id, next_id + n))))
        next_id += n
    return plan


def seeded_subset(ids: list[int], fraction: float, seed: int, tag: str) -> list[int]:
    k = round(len(ids) * fraction)
    return sorted(random.Random(f"{seed}-{tag}").sample(ids, k)) if k else []


def resolve_case(cfg: dict, case: dict) -> dict:
    """Validate and enrich a case with everything needed to render it. Adds 'problems'."""
    problems: list[str] = []
    ds = cfg["datasets"].get(case["dataset"])
    algo = cfg["algorithms"].get(case["algorithm"])
    if ds is None:
        problems.append(f"unknown dataset {case['dataset']}")
    if algo is None:
        problems.append(f"unknown algorithm {case['algorithm']}")
    if case["clients"] < 1:
        problems.append("clients must be >= 1")
    if not 0 <= case["straggler_fraction"] <= 1:
        problems.append("straggler fraction must be within [0, 1]")
    if case["partition"] not in PARTITIONS:
        problems.append(f"unknown partition mode {case['partition']}")

    alpha, alpha_problem = effective_alpha(cfg, case)
    if alpha_problem:
        problems.append(alpha_problem)

    model = ds["model"].get(case["algorithm"]) if ds else None
    if ds and not model:
        problems.append(f"no model configured for {case['dataset']}/{case['algorithm']} "
                        f"(datasets.{case['dataset']}.model.{case['algorithm']})")

    plan = plan_servers(cfg, case["clients"])
    if not plan:
        problems.append(f"{case['clients']} clients need "
                        f"{math.ceil(case['clients'] / int(cfg['max_clients_per_server']))} servers, "
                        f"config has {len(cfg['servers'])}")
    primary = plan[0][0] if plan else cfg["servers"][0]
    if not is_local(primary):
        problems.append("the first (primary) server must be this machine (context 'default', no repo_root): "
                        "generated files are bind-mounted from the run directory")
    if len(plan) > 1 and primary.get("address") in (None, "", "localhost", "127.0.0.1"):
        problems.append("multi-server runs need a routable 'address' for the primary server")

    all_ids = list(range(case["clients"]))
    proxied = seeded_subset(all_ids, case["proxy"].get("client_fraction", 0), case["seed"], "proxy") \
        if case["proxy"]["enabled"] else []
    if case["proxy"]["enabled"] and not 0 <= case["proxy"]["client_fraction"] <= 1:
        problems.append("proxy.client_fraction must be within [0, 1]")

    m4 = cfg["matchfl"]
    ineligible = []
    if case["system"] == "matchfl":
        if m4.get("ineligible_metadata") and m4.get("ineligible_fraction", 0) > 0:
            ineligible = seeded_subset(all_ids, m4["ineligible_fraction"], case["seed"], "ineligible")
        meta = ROOT / m4["metadata"]
        if meta.is_dir():
            missing = [i for i in all_ids if not (meta / f"{i}.ttl").exists()]
            if missing:
                problems.append(f"metadata directory lacks files for clients {missing[:5]}...")

    # Local file checks (only meaningful for servers whose files we can see).
    for server, _ids in plan:
        if not is_local(server):
            continue
        if ds and not (ROOT / ds["path"]).exists():
            problems.append(f"dataset not found at {ROOT / ds['path']}")
        if case["system"] == "matchfl" and not (ROOT / cfg["app_dir"] / "bin" / "app").exists():
            problems.append(f"Java app not found at {ROOT / cfg['app_dir']} (run gradle installDist)")
        if case["system"] == "matchfl" and not (ROOT / m4["query"]).exists():
            problems.append(f"query not found: {m4['query']}")
    if not (ROOT / cfg["baseline_dir"] / "pyproject.toml").exists():
        problems.append(f"baseline pyproject.toml not found under {cfg['baseline_dir']}")

    return dict(case, resolved_alpha=alpha, model=model, plan=plan, proxied_clients=proxied,
                ineligible_clients=ineligible, problems=sorted(set(problems)))


# --------------------------------------------------------------------------- #
# Rendering: pyproject.toml, toxics, Compose
# --------------------------------------------------------------------------- #


def toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value))


def strip_flwr_config(text: str) -> str:
    """Drop every [tool.flwr.app.config*] table from the baseline pyproject.toml."""
    out, skip = [], False
    for line in text.splitlines():
        m = re.match(r"\s*\[([^\]]+)\]", line)
        if m:
            skip = m.group(1).strip().startswith("tool.flwr.app.config")
        if not skip:
            out.append(line)
    return "\n".join(out).rstrip() + "\n"


def render_pyproject(cfg: dict, case: dict) -> str:
    ds = cfg["datasets"][case["dataset"]]
    algo = cfg["algorithms"][case["algorithm"]]
    fraction_evaluate = float(algo["fraction_evaluate"])
    sections = {
        "algorithm": {
            "name": ALGO_LABEL[case["algorithm"]],
            "num-server-rounds": case["rounds"],
            "fraction-fit": 1.0,
            "fraction-evaluate": fraction_evaluate,
            "min-evaluate-clients": case["clients"] if fraction_evaluate > 0 else 0,
            "min-available-clients": case["clients"],
            "local-epochs": int(algo["local_epochs"]),
            "learning-rate": float(algo["learning_rate"]),
            "stragglers-fraction": case["straggler_fraction"],
            "mu": float(algo["mu"]),
            "num-clients": case["clients"],
        },
        "dataset": {
            "path": ds["hf_path"],
            "power-law": case["partition"] == "powerlaw",
            "num-unique-labels-per-partition": int(ds["labels_per_partition"]),
            "num-unique-labels": int(ds["num_unique_labels"]),
            "preassigned-num-samples-per-label": int(ds["preassigned_samples_per_label"]),
            "seed": case["seed"],
            "mu": 0.0,
            "sigma": 2.0,
            "val-ratio": float(ds["val_ratio"]),
            "batch-size": int(ds["batch_size"]),
        },
        "fit": {"drop-client": bool(algo["drop_client"])},
        "model": {"name": case["model"], "num-classes": int(ds["num_classes"])},
    }
    if case["resolved_alpha"] is not None:
        sections["dataset"]["alpha"] = case["resolved_alpha"]

    base = (ROOT / cfg["baseline_dir"] / "pyproject.toml").read_text(encoding="utf8")
    out = [strip_flwr_config(base), "# ---- generated by experiments/run_experiments.py ----",
           "[tool.flwr.app.config]"]
    for name, values in sections.items():
        out.append(f"\n[tool.flwr.app.config.{name}]")
        out.extend(f"{k} = {toml_value(v)}" for k, v in values.items())
    return "\n".join(out) + "\n"


def render_toxics(proxy: dict) -> dict[str, dict]:
    toxics = {}
    for stream in ("upstream", "downstream"):
        if proxy.get("bandwidth_kbps", 0) > 0:
            toxics[f"bandwidth_{stream}"] = {
                "name": f"bandwidth-{stream}", "type": "bandwidth", "stream": stream,
                "toxicity": 1.0, "attributes": {"rate": int(proxy["bandwidth_kbps"])}}
        if proxy.get("latency_ms", 0) > 0 or proxy.get("jitter_ms", 0) > 0:
            toxics[f"latency_{stream}"] = {
                "name": f"latency-{stream}", "type": "latency", "stream": stream,
                "toxicity": 1.0, "attributes": {"latency": int(proxy.get("latency_ms", 0)),
                                                "jitter": int(proxy.get("jitter_ms", 0))}}
    return toxics


def gpu_reservation(cfg: dict) -> dict:
    if not cfg["resources"].get("gpu", True):
        return {}
    return {"devices": [{"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]}


def local_image(image: str, dockerfile: str, compose_dir: Path) -> dict:
    return {
        "image": image,
        "pull_policy": "build",
        "build": {
            "context": compose_relative_path(ROOT / "deploy" / "docker", compose_dir),
            "dockerfile": dockerfile,
        },
    }


def client_service(cfg: dict, case: dict, server: dict, primary: dict, client_id: int,
                   same_host: bool, compose_dir: Path) -> dict:
    res = cfg["resources"]
    ds = cfg["datasets"][case["dataset"]]
    proxied = client_id in case["proxied_clients"]
    ports = cfg["ports"]
    volumes = [f"{host_path(server, ds['path'], compose_dir)}:{ds['mount']}"]
    service = {
        **local_image(cfg["image"], "Dockerfile_fedprox", compose_dir),
        "networks": [NETWORK],
        "volumes": volumes,
        "deploy": {"resources": {
            "limits": {"cpus": str(res["client_cpus"]), "memory": str(res["client_memory"])},
            **({"reservations": gpu_reservation(cfg)} if gpu_reservation(cfg) else {}),
        }},
    }
    if case["system"] == "flower":
        if same_host:
            superlink = "toxiproxy:9092" if proxied else "superlink:9092"
            service["depends_on"] = ["toxiproxy" if proxied else "superlink"]
        else:
            superlink = f"{primary['address']}:{ports['proxy'] if proxied else ports['superlink']}"
        service["command"] = (f"flower-supernode --insecure --superlink {superlink} "
                              f"--node-config \"partition-id={client_id}\"")
        return service

    m4 = cfg["matchfl"]
    meta_dir = ROOT / m4["metadata"]
    if meta_dir.is_dir():
        metadata = f"{m4['metadata']}/{client_id}.ttl"
    elif client_id in case["ineligible_clients"]:
        metadata = m4["ineligible_metadata"]
    else:
        metadata = m4["metadata"]
    volumes += [f"{host_path(server, cfg['app_dir'], compose_dir)}:/opt/japp",
                f"{host_path(server, metadata, compose_dir)}:/opt/model.ttl"]
    if same_host:
        rbmq_host, rbmq_port = ("toxiproxy", 5672) if proxied else ("rabbitmq", 5672)
        service["depends_on"] = ["toxiproxy" if proxied else "rabbitmq"]
    else:
        rbmq_host = primary["address"]
        rbmq_port = ports["proxy"] if proxied else ports["rabbitmq"]
    service["environment"] = [f"JAVA_TOOL_OPTIONS={res['java_heap']}"]
    service["command"] = (
        f"bash -c \"/opt/japp/bin/app client --rbmq-host={rbmq_host} --rbmq-port={rbmq_port} "
        f"--model-path=/opt/model.ttl --cmd=\\\"flower-supernode --insecure --superlink localhost:9095 "
        f"--node-config 'partition-id={client_id}'\\\"\"")
    return service


def primary_services(cfg: dict, case: dict, server: dict, multi_host: bool, run_dir: Path,
                     compose_dir: Path) -> dict:
    """Superlink and, depending on the case, rabbitmq/monitor/toxiproxy/prometheus.

    Generated files (pyproject.toml, proxies.json, toxics/*.json) are written to
    run_dir and bind-mounted read-only; never use Compose inline configs for
    targets inside a bind-mounted directory, they get copied onto the host.
    """
    res, ports, ds = cfg["resources"], cfg["ports"], cfg["datasets"][case["dataset"]]
    pyproject = run_dir / "pyproject.toml"
    pyproject.write_text(render_pyproject(cfg, case), encoding="utf8", newline="\n")
    services: dict = {}
    flower_cmd = ("bash -c \"flower-superlink --insecure & until (echo > /dev/tcp/localhost/9093); "
                  "do sleep 1; done; flwr run . remote-deployment --stream; exit 1\"")

    superlink = {
        **local_image(cfg["image"], "Dockerfile_fedprox", compose_dir),
        "networks": [NETWORK],
        "working_dir": BASELINE_MOUNT,
        "volumes": [
            f"{host_path(server, cfg['baseline_dir'], compose_dir)}:{BASELINE_MOUNT}",
            f"../pyproject.toml:{BASELINE_MOUNT}/pyproject.toml:ro",
            f"{host_path(server, 'deploy/flower/config.toml', compose_dir)}:/root/.flwr/config.toml",
            f"{host_path(server, ds['path'], compose_dir)}:{ds['mount']}",
        ],
        "deploy": {"resources": {"reservations": {
            "cpus": str(res["server_cpus"]), "memory": str(res["server_memory"]),
            **gpu_reservation(cfg)}}},
    }

    if case["system"] == "flower":
        superlink["command"] = flower_cmd
        if multi_host:
            superlink["ports"] = [f"{ports['superlink']}:9092"]
    else:
        m4 = cfg["matchfl"]
        services["rabbitmq"] = {**local_image(cfg["rabbit_image"], "Dockerfile_rabbit", compose_dir),
                                "networks": [NETWORK],
                                **({"ports": [f"{ports['rabbitmq']}:5672"]} if multi_host else {})}
        services["monitor"] = {
            **local_image(cfg["image"], "Dockerfile_fedprox", compose_dir),
            "networks": [NETWORK], "depends_on": ["rabbitmq"],
            "environment": [f"JAVA_TOOL_OPTIONS={res['java_heap']}"],
            "volumes": [f"{host_path(server, cfg['app_dir'], compose_dir)}:/opt/japp"],
            "command": (f"bash -c \"/opt/japp/bin/app monitor --rbmq-host=rabbitmq "
                        f"--strictness={m4['monitor_strictness']} --max-synonyms={m4['monitor_max_synonyms']}\""),
        }
        superlink["depends_on"] = ["rabbitmq"]
        superlink["environment"] = [f"JAVA_TOOL_OPTIONS={res['java_heap']}"]
        superlink["volumes"] += [f"{host_path(server, m4['query'], compose_dir)}:/opt/query.rq",
                                 f"{host_path(server, cfg['app_dir'], compose_dir)}:/opt/japp"]
        superlink["command"] = ("bash -c \"/opt/japp/bin/app server --rbmq-host=rabbitmq "
                                "--query-path=/opt/query.rq; exit 1\"")
    services["superlink"] = superlink

    if case["proxy"]["enabled"]:
        upstream = "superlink:9092" if case["system"] == "flower" else "rabbitmq:5672"
        listen_port = 9092 if case["system"] == "flower" else 5672
        proxy_name = "flower-proxy" if case["system"] == "flower" else "rabbitmq-proxy"
        proxy_dir = run_dir / "proxy"
        (proxy_dir / "toxics").mkdir(parents=True, exist_ok=True)
        (proxy_dir / "proxies.json").write_text(json.dumps(
            [{"name": proxy_name, "listen": f"0.0.0.0:{listen_port}", "upstream": upstream, "enabled": True}],
            indent=2), encoding="utf8")
        for key, toxic in render_toxics(case["proxy"]).items():
            (proxy_dir / "toxics" / f"{key}.json").write_text(json.dumps(toxic, indent=2), encoding="utf8")
        services["toxiproxy"] = {
            "image": "ghcr.io/shopify/toxiproxy:latest", "networks": [NETWORK],
            "depends_on": [upstream.split(":")[0]],
            "volumes": ["../proxy/proxies.json:/config/toxiproxy.json:ro"],
            "command": ["-proxy-metrics=true", "-runtime-metrics=true", "-host=0.0.0.0",
                        "-config=/config/toxiproxy.json"],
            **({"ports": [f"{ports['proxy']}:{listen_port}"]} if multi_host else {}),
        }
        services["toxiproxy_side_car"] = {
            "image": "alpine/curl:8.19.0", "networks": [NETWORK],
            "depends_on": {"toxiproxy": {"condition": "service_started"}},
            "volumes": ["../proxy/toxics:/config/toxics:ro"],
            "entrypoint": (
                "sh -c \"while ! wget -q --spider http://toxiproxy:8474/version; do sleep 0.5; done; "
                "for file in /config/toxics/*.json; do [ -f \\\"$$file\\\" ] || continue; "
                f"curl -s -X POST http://toxiproxy:8474/proxies/{proxy_name}/toxics "
                "-H 'Content-Type: application/json' -d @\\\"$$file\\\"; echo; done\""),
        }
    if case["proxy"]["enabled"] or case["system"] == "matchfl":
        prom_dependencies = ["toxiproxy"] if case["proxy"]["enabled"] else ["rabbitmq"]
        services["prometheus"] = {
            "image": "prom/prometheus:latest", "networks": [NETWORK],
            "depends_on": prom_dependencies,
            "volumes": [f"{host_path(server, 'deploy/resources/prometheus.yml', compose_dir)}:"
                        "/etc/prometheus/prometheus.yml"],
            "ports": [f"{ports['prometheus']}:9090"],
            "command": ["--config.file=/etc/prometheus/prometheus.yml",
                        "--storage.tsdb.path=/prometheus"],
        }
    return services


def render_compose_files(cfg: dict, case: dict, project: str, run_dir: Path) -> dict[str, dict]:
    """One Compose document per participating server, keyed by server name."""
    plan = case["plan"]
    primary = plan[0][0]
    multi_host = len(plan) > 1
    compose_dir = run_dir / "compose"
    documents = {}
    for index, (server, ids) in enumerate(plan):
        services = (primary_services(cfg, case, server, multi_host, run_dir, compose_dir)
                    if index == 0 else {})
        for cid in ids:
            services[f"supernode-{cid}"] = client_service(
                cfg, case, server, primary, cid, same_host=index == 0, compose_dir=compose_dir)
        documents[server["name"]] = {"name": project, "services": services, "networks": {NETWORK: None}}
    return documents


class _Dumper(yaml.SafeDumper):
    pass


def _str_presenter(dumper, data):
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_Dumper.add_representer(str, _str_presenter)


def dump_yaml(data, path: Path) -> None:
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        yaml.dump(data, fh, Dumper=_Dumper, sort_keys=False, width=4096)


# --------------------------------------------------------------------------- #
# Docker helpers
# --------------------------------------------------------------------------- #


def docker_cmd(cfg: dict, server: dict, *args: str) -> list[str]:
    cmd = list(cfg["docker"])
    if server.get("context") not in (None, "", "default"):
        cmd += ["--context", server["context"]]
    return cmd + list(args)


def run(cmd: list[str], check: bool = True, capture: bool = False, log_file: Path | None = None,
        timeout: float | None = None) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    if log_file:
        with open(log_file, "w", encoding="utf8", errors="replace") as fh:
            return subprocess.run(cmd, check=check, stdout=fh, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return subprocess.run(cmd, check=check, capture_output=capture, text=True,
                          encoding="utf8", errors="replace", timeout=timeout)


def compose(cfg: dict, server: dict, compose_file: Path, *args: str, **kw) -> subprocess.CompletedProcess:
    return run(docker_cmd(cfg, server, "compose", "-f", str(compose_file), *args), **kw)


def superlink_state(cfg: dict, server: dict, compose_file: Path) -> str | None:
    ids = compose(cfg, server, compose_file, "ps", "-a", "-q", "superlink", capture=True, check=False)
    cid = ids.stdout.strip().splitlines()[0] if ids.stdout.strip() else None
    if not cid:
        return None
    state = run(docker_cmd(cfg, server, "inspect", "-f", "{{.State.Status}}", cid), capture=True, check=False)
    return state.stdout.strip() or None


def latest_round(cfg: dict, server: dict, compose_file: Path) -> int | None:
    out = compose(cfg, server, compose_file, "logs", "--no-color", "--tail", "200", "superlink",
                  capture=True, check=False).stdout
    rounds = ROUND_RE.findall(out)
    return int(rounds[-1]) if rounds else None


# --------------------------------------------------------------------------- #
# Log parsing
# --------------------------------------------------------------------------- #

ROUND_RE = re.compile(r"\[ROUND (\d+)\]")
FIT_RE = re.compile(r"fit progress: \((\d+), ([-+0-9.eE]+), \{'accuracy': ([-+0-9.eE]+)\}, ([-+0-9.eE]+)\)")
FINISHED_RE = re.compile(r"Run finished (\d+) round\(s\) in ([0-9.]+)s")
HISTORY_RE = re.compile(r"History \((loss|metrics), (centralized|distributed)(?:, (fit|evaluate))?\)")
TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z")
PUBLISH_QUERY_RE = re.compile(r"PUBLISH : SERVER_QUERY:([^:\s]+):")
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
FLOWER_ROUNDS_RE = re.compile(r"Number of rounds:\s*(\d+)")
FLOWER_INITIAL_EVAL_RE = re.compile(r"Initial global evaluation results:\s*(\{.*\})")
FLOWER_AGGREGATE_RE = re.compile(r"Aggregated MetricRecord:\s*(\{.*\})")
FLOWER_EXIT_RE = re.compile(r"Flower run CLI exited with code (\d+)")
FLOWER_ALGORITHM_RE = re.compile(r"\[M4ML\] Algorithm: ([A-Za-z]+); proximal_mu=(" + NUM + r")")
FLOWER_METRIC_RE = re.compile(r"'([^']+)':\s*(" + NUM + r")")
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def parse_ts(line: str) -> float | None:
    m = TS_RE.search(line)
    if not m:
        return None
    frac = (m.group(2) or "0")[:6].ljust(6, "0")
    return datetime.fromisoformat(f"{m.group(1)}.{frac}+00:00").timestamp()


def parse_superlink_log(text: str) -> dict:
    """Extract per-round metrics and the run summary from a superlink log."""
    flower_lines = [ANSI_RE.sub("", line) for line in text.splitlines()]
    if any(FLOWER_AGGREGATE_RE.search(line) for line in flower_lines):
        return parse_flower_serverapp_log(flower_lines)

    lines = text.splitlines()
    rounds: dict[int, dict] = {}
    row = lambda r: rounds.setdefault(r, {"round": r})  # noqa: E731

    start_ts, round_start = None, {}
    for line in lines:
        m = ROUND_RE.search(line)
        if m:
            ts = parse_ts(line)
            n = int(m.group(1))
            round_start[n] = ts
            if n == 1 and ts is not None:
                start_ts = ts
        m = FIT_RE.search(line)
        if m:
            r = row(int(m.group(1)))
            r["loss_centralized"] = float(m.group(2))
            r["accuracy_centralized"] = float(m.group(3))
            r["elapsed_s"] = float(m.group(4))
        if "[SUMMARY]" in line and start_ts is not None:
            round_start["summary"] = parse_ts(line)

    # Elapsed from log timestamps when the app does not report it itself.
    if start_ts is not None:
        ordered = sorted(k for k in round_start if isinstance(k, int))
        for i, n in enumerate(ordered):
            end = round_start.get(ordered[i + 1]) if i + 1 < len(ordered) else round_start.get("summary")
            if end is not None and "elapsed_s" not in row(n):
                row(n)["elapsed_s"] = round(end - start_ts, 3)

    summary = {"finished_rounds": None, "flower_elapsed_s": None}
    m = FINISHED_RE.search(text)
    if m:
        summary = {"finished_rounds": int(m.group(1)), "flower_elapsed_s": float(m.group(2))}
        tail = text[m.end():]
        headers = list(HISTORY_RE.finditer(tail))
        for i, h in enumerate(headers):
            block = tail[h.end(): headers[i + 1].start() if i + 1 < len(headers) else None]
            kind, scope, phase = h.groups()
            if kind == "loss":
                for rn, val in re.findall(rf"round (\d+): ({NUM})", block):
                    row(int(rn))[f"loss_{scope}"] = float(val)
            else:
                acc = re.search(r"'accuracy':\s*\[(.*?)\]", block, re.S)
                if acc:
                    col = "train_accuracy" if phase == "fit" else f"accuracy_{scope}"
                    for rn, val in re.findall(rf"\((\d+),\s*({NUM})\)", acc.group(1)):
                        row(int(rn))[col] = float(val)
    return {"rounds": [rounds[k] for k in sorted(rounds)], **summary}


def parse_flower_serverapp_log(lines: list[str]) -> dict:
    """Extract Flower ServerApp's per-round aggregated train/evaluation metrics."""
    rounds: dict[int, dict] = {}
    configured_rounds = None
    cli_exit_code = None
    current_round = 0
    start_ts = None
    run_start_ts = None
    exit_ts = None
    algorithm = None
    proximal_mu = None

    def row(round_number: int) -> dict:
        return rounds.setdefault(round_number, {"round": round_number})

    for line in lines:
        if "Flower run CLI started" in line and run_start_ts is None:
            run_start_ts = parse_ts(line)

        match = FLOWER_ALGORITHM_RE.search(line)
        if match:
            algorithm = match.group(1)
            proximal_mu = float(match.group(2))

        match = FLOWER_ROUNDS_RE.search(line)
        if match:
            configured_rounds = int(match.group(1))

        match = FLOWER_EXIT_RE.search(line)
        if match:
            cli_exit_code = int(match.group(1))
            exit_ts = parse_ts(line)

        match = FLOWER_INITIAL_EVAL_RE.search(line)
        if match:
            metrics = {key: float(value) for key, value in FLOWER_METRIC_RE.findall(match.group(1))}
            if "eval_loss" in metrics:
                row(0)["eval_loss"] = metrics["eval_loss"]
            if "eval_acc" in metrics:
                row(0)["eval_acc"] = metrics["eval_acc"]

        match = FLOWER_AGGREGATE_RE.search(line)
        if not match:
            continue
        metrics = {key: float(value) for key, value in FLOWER_METRIC_RE.findall(match.group(1))}
        timestamp = parse_ts(line)
        if "train_loss" in metrics:
            current_round += 1
            start_ts = start_ts if start_ts is not None else timestamp
            row(current_round)["train_loss"] = metrics["train_loss"]
            if timestamp is not None and start_ts is not None:
                row(current_round)["elapsed_s"] = round(timestamp - start_ts, 3)
        if "eval_loss" in metrics or "eval_acc" in metrics:
            target_round = max(current_round, 1)
            if "eval_loss" in metrics:
                row(target_round)["eval_loss"] = metrics["eval_loss"]
            if "eval_acc" in metrics:
                row(target_round)["eval_acc"] = metrics["eval_acc"]
            if timestamp is not None and start_ts is not None:
                row(target_round)["elapsed_s"] = round(timestamp - start_ts, 3)

    completed_rounds = [
        number for number, metrics in rounds.items()
        if number > 0 and ("eval_loss" in metrics or "eval_acc" in metrics)
    ]
    complete = (
        cli_exit_code == 0
        and configured_rounds is not None
        and len(completed_rounds) == configured_rounds
        and completed_rounds == list(range(1, configured_rounds + 1))
    )
    elapsed_start_ts = run_start_ts if run_start_ts is not None else start_ts
    elapsed = (round(exit_ts - elapsed_start_ts, 3)
               if exit_ts is not None and elapsed_start_ts is not None else None)
    return {
        "rounds": [rounds[number] for number in sorted(rounds)],
        "finished_rounds": configured_rounds if complete else None,
        "flower_elapsed_s": elapsed,
        "configured_rounds": configured_rounds,
        "cli_exit_code": cli_exit_code,
        "algorithm": algorithm,
        "proximal_mu": proximal_mu,
    }


METRIC_COLUMNS = ["round", "elapsed_s", "loss_centralized", "accuracy_centralized",
                  "loss_distributed", "accuracy_distributed", "train_accuracy", "train_loss",
                  "eval_loss", "eval_acc"]


def write_metrics_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=METRIC_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def target_metrics(rows: list[dict], target: float | None) -> dict:
    if target is None:
        return {"rounds_to_target": "unavailable (no target specified)", "time_to_target_s": None}
    for r in rows:
        acc = r.get("accuracy_centralized", r.get("accuracy_distributed"))
        if acc is not None and acc >= target and r["round"] > 0:
            return {"target_accuracy": target, "rounds_to_target": r["round"],
                    "time_to_target_s": r.get("elapsed_s")}
    return {"target_accuracy": target, "rounds_to_target": None, "time_to_target_s": None}


# --------------------------------------------------------------------------- #
# Prometheus export
# --------------------------------------------------------------------------- #

PROM_QUERIES = ["toxiproxy_proxy_sent_bytes_total", "toxiproxy_proxy_received_bytes_total"]
RABBITMQ_PROM_QUERIES = [
    "rabbitmq_connection_incoming_bytes_total",
    "rabbitmq_connection_outgoing_bytes_total",
]


def export_prometheus(base_url: str, start: float, end: float, step_s: int, run_dir: Path,
                      queries: list[str] | None = None) -> str | None:
    queries = queries or PROM_QUERIES
    rows, errors = [], []
    for query in queries:
        params = urllib.parse.urlencode({"query": query, "start": start, "end": end, "step": step_s})
        try:
            with urllib.request.urlopen(f"{base_url}/api/v1/query_range?{params}", timeout=30) as resp:
                data = json.load(resp)
        except Exception as exc:  # noqa: BLE001 - report and continue
            errors.append(f"{query}: {exc}")
            continue
        for series in data.get("data", {}).get("result", []):
            labels = json.dumps(series.get("metric", {}), sort_keys=True)
            for ts, val in series.get("values", []):
                rows.append({"timestamp": ts, "metric": query, "labels": labels, "value_bytes": val})
    with open(run_dir / "prometheus.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=["timestamp", "metric", "labels", "value_bytes"])
        w.writeheader()
        w.writerows(rows)
    (run_dir / "prometheus_queries.json").write_text(json.dumps({
        "base_url": base_url, "queries": queries, "start": start, "end": end, "step_s": step_s,
        "units": "bytes (Toxiproxy counters, cumulative)", "errors": errors}, indent=2), encoding="utf8")
    return "; ".join(errors) or None


# --------------------------------------------------------------------------- #
# Run lifecycle
# --------------------------------------------------------------------------- #


def new_run_dir(cfg: dict, case: dict, run_name: str | None) -> tuple[Path, str]:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    if run_name:
        run_id += f"-{re.sub(r'[^A-Za-z0-9_-]+', '-', run_name)}"
    base = ROOT / cfg["results_root"] / case["experiment"] / case["name"]
    run_dir, n = base / run_id, 1
    while run_dir.exists():
        n += 1
        run_dir = base / f"{run_id}-{n}"
    run_dir.mkdir(parents=True)
    return run_dir, run_dir.name


def write_status(run_dir: Path, status: dict) -> None:
    (run_dir / "status.json").write_text(json.dumps(status, indent=2, default=str), encoding="utf8")


def prepare_run(cfg: dict, case: dict, run_name: str | None) -> tuple[Path, dict[str, Path], str]:
    run_dir, run_id = new_run_dir(cfg, case, run_name)
    project = f"eval_{re.sub(r'[^a-z0-9_]+', '_', run_id.lower())}"
    documents = render_compose_files(cfg, case, project, run_dir)
    (run_dir / "compose").mkdir()
    files = {}
    for server_name, doc in documents.items():
        files[server_name] = run_dir / "compose" / f"{server_name}.yaml"
        dump_yaml(doc, files[server_name])

    resolved = {k: v for k, v in case.items() if k not in ("plan", "problems")}
    resolved["servers"] = [{"name": s["name"], "context": s.get("context"), "clients": ids}
                           for s, ids in case["plan"]]
    resolved["settings"] = {k: cfg[k] for k in ("datasets", "algorithms", "resources", "matchfl",
                                                "partition", "image", "app_dir", "baseline_dir")}
    resolved["settings"]["datasets"] = {case["dataset"]: cfg["datasets"][case["dataset"]]}
    resolved["settings"]["algorithms"] = {case["algorithm"]: cfg["algorithms"][case["algorithm"]]}
    dump_yaml(resolved, run_dir / "config.yaml")

    (run_dir / "partitions.json").write_text(json.dumps({
        "dataset": case["dataset"], "mode": case["partition"], "alpha_requested": case["alpha"],
        "alpha_applied": case["resolved_alpha"], "seed": case["seed"], "num_clients": case["clients"],
        "labels_per_partition": cfg["datasets"][case["dataset"]]["labels_per_partition"],
        "note": "Partitions are built inside each client by the Flower app's DistributionPartitioner "
                "from these settings; per-client sample counts appear in the client logs.",
        "clients_per_server": {s["name"]: ids for s, ids in case["plan"]},
        "proxied_clients": case["proxied_clients"],
    }, indent=2), encoding="utf8")

    if case["system"] == "matchfl":
        m4 = cfg["matchfl"]
        with open(run_dir / "matching.csv", "w", newline="", encoding="utf8") as fh:
            w = csv.writer(fh)
            w.writerow(["client_id", "server", "metadata", "expected_eligible", "proxied"])
            for server, ids in case["plan"]:
                for cid in ids:
                    if (ROOT / m4["metadata"]).is_dir():
                        meta, eligible = f"{m4['metadata']}/{cid}.ttl", ""
                    elif cid in case["ineligible_clients"]:
                        meta, eligible = m4["ineligible_metadata"], False
                    else:
                        meta, eligible = m4["metadata"], True
                    w.writerow([cid, server["name"], meta, eligible, cid in case["proxied_clients"]])
    return run_dir, files, project


def collect_logs(cfg: dict, case: dict, files: dict[str, Path], run_dir: Path) -> str:
    logs = run_dir / "logs"
    logs.mkdir(exist_ok=True)
    primary, primary_file = case["plan"][0][0], files[case["plan"][0][0]["name"]]
    for server, _ids in case["plan"]:
        compose(cfg, server, files[server["name"]], "logs", "--no-color", "--timestamps",
                check=False, log_file=logs / f"{server['name']}.log")
    compose(cfg, primary, primary_file, "logs", "--no-color", "--timestamps", "superlink",
            check=False, log_file=logs / "superlink.log")
    if case["system"] == "matchfl":
        compose(cfg, primary, primary_file, "logs", "--no-color", "--timestamps", "monitor",
                check=False, log_file=logs / "monitor.log")
    return (logs / "superlink.log").read_text(encoding="utf8", errors="replace")


def teardown(cfg: dict, case: dict, files: dict[str, Path]) -> None:
    for server, _ids in reversed(case["plan"]):
        compose(cfg, server, files[server["name"]], "down", "-v", "--remove-orphans", check=False)


def execute_run(cfg: dict, case: dict, run_dir: Path, files: dict[str, Path], target: float | None) -> dict:
    plan = case["plan"]
    primary, primary_file = plan[0][0], files[plan[0][0]["name"]]
    timeout_s = float(cfg["timeout_minutes"]) * 60
    status = {"status": "failed", "reason": None, "started_at": datetime.now(timezone.utc).isoformat()}
    started = time.time()
    try:
        compose(cfg, primary, primary_file, "up", "-d", timeout=timeout_s)
        for server, _ids in plan[1:]:
            time.sleep(15)
            compose(cfg, server, files[server["name"]], "up", "-d", timeout=timeout_s)

        state, last_round = None, None
        while time.time() - started < timeout_s:
            time.sleep(float(cfg["poll_seconds"]))
            state = superlink_state(cfg, primary, primary_file)
            if state in ("exited", "dead", None):
                break
            current = latest_round(cfg, primary, primary_file)
            if current != last_round:
                last_round = current
                print(f"  [{case['name']}] round {current}/{case['rounds']} "
                      f"after {int(time.time() - started)}s", flush=True)
        else:
            status["status"], status["reason"] = "timed_out", f"superlink still running after {cfg['timeout_minutes']} min"
        finished = time.time()
        status["superlink_state"] = state
    except KeyboardInterrupt:
        status["status"], status["reason"], finished = "aborted", "interrupted by user", time.time()
    except subprocess.CalledProcessError as exc:
        status["status"], status["reason"], finished = "failed", f"docker command failed: {exc}", time.time()
    except subprocess.TimeoutExpired as exc:
        status["status"], status["reason"], finished = "timed_out", f"docker command did not return: {exc.cmd}", time.time()

    try:
        log_text = collect_logs(cfg, case, files, run_dir)
        parsed = parse_superlink_log(log_text)
        write_metrics_csv(parsed["rounds"], run_dir / "metrics.csv")
        status.update({
            "rounds_configured": case["rounds"],
            "rounds_completed": parsed["finished_rounds"] if parsed["finished_rounds"] is not None
            else max((r["round"] for r in parsed["rounds"]), default=0),
            "flower_elapsed_s": parsed["flower_elapsed_s"],
            "wall_clock_s": round(finished - started, 1),
            **target_metrics(parsed["rounds"], target),
        })
        if status["status"] not in ("timed_out", "aborted"):
            if parsed["finished_rounds"] == case["rounds"]:
                status["status"], status["reason"] = "completed", None
            elif parsed["finished_rounds"] is not None:
                status["reason"] = f"run finished after {parsed['finished_rounds']} of {case['rounds']} rounds"
            elif status["reason"] is None:
                status["reason"] = "superlink exited without a Flower run summary; see logs/superlink.log"
        if case["system"] == "matchfl" and (run_dir / "logs" / "monitor.log").exists():
            monitor = (run_dir / "logs" / "monitor.log").read_text(encoding="utf8", errors="replace")
            selected = sorted(set(PUBLISH_QUERY_RE.findall(monitor)))
            status["selected_clients"] = len(selected)
            status["expected_eligible_clients"] = (case["clients"] - len(case["ineligible_clients"])
                                                   if not (ROOT / cfg["matchfl"]["metadata"]).is_dir() else None)
            status["selection_correct"] = (status["selected_clients"] == status["expected_eligible_clients"]
                                           if status["expected_eligible_clients"] is not None else None)
        if case["proxy"]["enabled"] or case["system"] == "matchfl":
            host = "localhost" if is_local(primary) else primary["address"]
            queries = RABBITMQ_PROM_QUERIES if case["system"] == "matchfl" else PROM_QUERIES
            err = export_prometheus(f"http://{host}:{cfg['ports']['prometheus']}", started, finished,
                                    int(case["proxy"].get("prometheus_step_s", 5)), run_dir,
                                    queries=queries)
            if err:
                status["prometheus_error"] = err
    finally:
        teardown(cfg, case, files)
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
    return status


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def describe(case: dict) -> str:
    servers = ",".join(f"{s['name']}:{len(ids)}" for s, ids in case["plan"]) or "-"
    alpha = f" alpha={case['resolved_alpha']:g}" if case["resolved_alpha"] is not None else ""
    extra = f" stragglers={case['straggler_fraction']:g}" if case["straggler_fraction"] else ""
    extra += " proxy" if case["proxy"]["enabled"] else ""
    return f"{case['experiment']:<14} {case['name']:<48} servers={servers}{alpha}{extra}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = apply_cli_to_config(load_config(args.config), args)
    cases = [resolve_case(cfg, c) for c in select_cases(cfg, args)]
    if not cases:
        sys.exit("no cases match the given filters")

    print(f"{len(cases)} case(s); results under {ROOT / cfg['results_root']}")
    for c in cases:
        print(("  OK  " if not c["problems"] else "  !!  ") + describe(c))
        for p in c["problems"]:
            print(f"        - {p}")
    if args.list:
        return 0

    summary = []
    for i, case in enumerate(cases, 1):
        print(f"\n=== [{i}/{len(cases)}] {case['name']} ===")
        if case["problems"]:
            run_dir, _ = new_run_dir(cfg, case, args.run_name)
            write_status(run_dir, {"status": "invalid", "reason": case["problems"], "case": case_public(case)})
            summary.append((case["name"], "invalid", run_dir))
            continue
        run_dir, files, _project = prepare_run(cfg, case, args.run_name)
        print(f"run dir: {run_dir}")
        print(yaml.safe_dump({k: case[k] for k in ("dataset", "clients", "algorithm", "system", "partition",
                                                     "resolved_alpha", "straggler_fraction", "rounds",
                                                     "seed", "model", "proxy")}, sort_keys=False).rstrip())
        if not args.run:
            state = "dry_run" if args.dry_run else "prepared"
            write_status(run_dir, {"status": state, "case": case_public(case)})
            summary.append((case["name"], state, run_dir))
            continue
        status = execute_run(cfg, case, run_dir, files, args.target_accuracy)
        status["case"] = case_public(case)
        write_status(run_dir, status)
        print(f"-> {status['status']}" + (f" ({status['reason']})" if status.get("reason") else ""))
        summary.append((case["name"], status["status"], run_dir))
        if status["status"] == "aborted":
            break

    print("\nSummary:")
    for name, state, run_dir in summary:
        try:
            display_path = run_dir.relative_to(ROOT)
        except ValueError:
            display_path = run_dir
        print(f"  {state:<10} {name:<48} {display_path}")
    return 0 if all(s in ("completed", "dry_run", "prepared") for _, s, _ in summary) else 1


def case_public(case: dict) -> dict:
    return {k: v for k, v in case.items() if k not in ("plan", "problems")}


if __name__ == "__main__":
    sys.exit(main())
