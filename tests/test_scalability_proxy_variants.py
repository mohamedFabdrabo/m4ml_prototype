import copy
import json
import shutil
import subprocess
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCALABILITY = ROOT / "deploy/compose/scalability"
SMALL = ("minst_5", "minst_10", "minst_20", "cifar100_5", "cifar100_10")
CASES = (*SMALL, "minst_50", "minst_90")


def load(system, case):
    return yaml.safe_load((SCALABILITY / system / f"{case}.yaml").read_text())


def command_replace(command, before, after):
    if isinstance(command, str):
        return command.replace(before, after)
    return [part.replace(before, after) for part in command]


class ScalabilityProxyVariantTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("docker"), "Docker CLI is not installed")
    def test_direct_flower_selection_matches_client_data_and_uses_random_fedavg(self):
        def resolved(path):
            output = subprocess.run(
                ["docker", "compose", "-f", str(path), "config", "--format", "json"],
                check=True, capture_output=True, text=True,
            )
            return json.loads(output.stdout)["services"]

        direct = resolved(SCALABILITY / "flower/cifar100_10_selection.yaml")
        original = resolved(SCALABILITY / "flower/cifar100_10_no_proxy.yaml")
        middleware = resolved(SCALABILITY / "m4ml/cifar100_10_selection.yaml")
        nodes = [f"super_node_{index}" for index in range(10)]
        self.assertEqual(set(direct), {"superlink", *nodes})
        link = direct["superlink"]
        self.assertEqual(link["environment"]["M4ML_SELECTION_MODE"], "random")
        self.assertEqual(link["environment"]["M4ML_ALGORITHM"], "FedAvg")
        self.assertEqual(link["environment"]["M4ML_MIN_AVAILABLE_NODES"], "10")
        self.assertEqual(link["environment"]["M4ML_NUM_CLASSES"], "100")
        self.assertEqual(link["image"], middleware["superlink"]["image"])
        mounts = lambda service: {volume["target"]: volume["source"] for volume in service["volumes"]}
        for target in ("/quickstart-docker", "/quickstart-docker/partition_eval", "/partitions_train"):
            self.assertEqual(mounts(link)[target], mounts(middleware["superlink"])[target])
        self.assertTrue(next(volume["read_only"] for volume in link["volumes"]
                             if volume["target"] == "/partitions_train"))
        for node in nodes:
            with self.subTest(node=node):
                self.assertEqual(direct[node], original[node])
                for target in ("/partition_train", "/partition_eval"):
                    self.assertEqual(mounts(direct[node])[target], mounts(middleware[node])[target])

    def test_new_variants_preserve_original_workloads(self):
        for system in ("flower", "m4ml"):
            no_proxy_cases = (*SMALL, *(("minst_50", "minst_90") if system == "m4ml" else ()))
            for case in no_proxy_cases:
                with self.subTest(system=system, case=case, variant="no_proxy"):
                    original = load(system, case)
                    candidate = load(system, f"{case}_no_proxy")
                    expected = copy.deepcopy(original)
                    services = expected["services"]
                    del services["toxiproxy"]
                    del services["toxiproxy_side_car"]
                    before, after = (("toxiproxy:9092", "superlink:9092") if system == "flower"
                                     else ("--rbmq-host=toxiproxy", "--rbmq-host=rabbitmq"))
                    for name, service in services.items():
                        if name.startswith("super_node_"):
                            service.pop("depends_on", None)
                            if case in SMALL:
                                service["depends_on"] = (
                                    {"superlink": {"condition": "service_healthy"}}
                                    if system == "flower" else ["rabbitmq"]
                                )
                            service["command"] = command_replace(service["command"], before, after)
                    self.assertEqual(candidate, expected)

        for system, cases in (("flower", ("minst_50", "minst_90")),):
            for case in cases:
                with self.subTest(system=system, case=case, variant="with_proxy"):
                    original = load(system, case)
                    if system == "flower" and case == "minst_50":
                        original = load(system, "minst_50_no_proxy")
                    candidate = load(system, f"{case}_with_proxy")
                    services = candidate["services"]
                    proxy = services.pop("toxiproxy")
                    sidecar = services.pop("toxiproxy_side_car")
                    self.assertEqual(proxy["deploy"]["placement"]["constraints"], ["node.role == manager"])
                    self.assertEqual(sidecar["deploy"]["placement"]["constraints"], ["node.role == manager"])
                    proxy_name = "flower-proxy" if system == "flower" else "rabbitmq-proxy"
                    self.assertIn(f"/proxies/{proxy_name}/toxics", sidecar["entrypoint"][-1])
                    self.assertIn("toxic_profiles/default", sidecar["volumes"][0])
                    expected_config = "flower_proxy.json" if system == "flower" else "proxies.json"
                    self.assertIn(expected_config, proxy["volumes"][0])
                    for name, service in services.items():
                        if not name.startswith("super_node_"):
                            continue
                        if system == "flower":
                            self.assertIn("--superlink toxiproxy:9092", service["command"][-1])
                            self.assertIn("('toxiproxy', 9092)", service["command"][-1])
                            service["command"] = [
                                part.replace(
                                    "; socket.create_connection(('toxiproxy', 9092), 2).close()", ""
                                )
                                    .replace("--superlink toxiproxy:9092", "--superlink superlink:9092")
                                for part in service["command"]
                            ]
                        else:
                            self.assertIn("--rbmq-host=toxiproxy", service["command"])
                            service["command"] = service["command"].replace(
                                "--rbmq-host=toxiproxy", "--rbmq-host=rabbitmq"
                            )
                    self.assertEqual(candidate, original)

    def test_all_paired_configs_wait_for_clients_and_have_limits(self):
        for system in ("flower", "m4ml"):
            for case in CASES:
                variants = (case, f"{case}_no_proxy")
                if system == "flower" and case in ("minst_50", "minst_90"):
                    variants = (f"{case}_with_proxy",
                                "minst_50_no_proxy" if case == "minst_50" else case)
                for variant in variants:
                    with self.subTest(system=system, variant=variant):
                        services = load(system, variant)["services"]
                        count = int(case.rsplit("_", 1)[1])
                        environment = services["superlink"]["environment"]
                        if isinstance(environment, list):
                            environment = dict(item.split("=", 1) for item in environment)
                        self.assertEqual(str(environment["M4ML_MIN_AVAILABLE_NODES"]), str(count))
                        clients = [s for name, s in services.items() if name.startswith("super_node_")]
                        self.assertEqual(len(clients), count)
                        for client in clients:
                            self.assertEqual(client["deploy"]["resources"]["limits"]["memory"], "2G")

    def test_scalability_files_do_not_deploy_prometheus(self):
        for path in SCALABILITY.glob("*/*.yaml"):
            with self.subTest(path=path):
                self.assertNotIn("prometheus", path.read_text().lower())

    def test_original_flower_and_matchfl_share_workloads(self):
        for case in CASES:
            with self.subTest(case=case):
                flower = load("flower", "minst_50_no_proxy" if case == "minst_50" else case)["services"]
                matchfl = load("m4ml", case)["services"]
                nodes = [name for name in flower if name.startswith("super_node_")]
                self.assertEqual(set(nodes), {n for n in matchfl if n.startswith("super_node_")})
                for name in ["superlink", *nodes]:
                    f, m = flower[name], matchfl[name]
                    self.assertEqual(f["image"], m["image"])
                    self.assertEqual(f.get("deploy"), m.get("deploy"))
                    mounts = lambda service: [v for v in service["volumes"]
                                               if ":/partition_train" in v or ":/partition_eval" in v
                                               or ":/quickstart-docker/partition_eval" in v]
                    self.assertEqual(mounts(f), mounts(m))

    def test_aligned_flower_50_only_changes_client_19_placement(self):
        original = load("flower", "minst_50")
        aligned = load("flower", "minst_50_no_proxy")
        constraints = aligned["services"]["super_node_19"]["deploy"]["placement"]["constraints"]
        self.assertIn("node.hostname == mon6", constraints)
        constraints[constraints.index("node.hostname == mon6")] = "node.hostname == mon5"
        self.assertEqual(aligned, original)

    @unittest.skipUnless(shutil.which("docker"), "Docker CLI is not installed")
    def test_scalability_files_validate_with_correct_docker_mode(self):
        for system in ("flower", "m4ml"):
            for path in sorted((SCALABILITY / system).glob("*.yaml")):
                with self.subTest(system=system, path=path):
                    cmd = (["docker", "stack", "config", "-c", str(path)]
                           if path.stem.startswith(("minst_50", "minst_90"))
                           else ["docker", "compose", "-f", str(path), "config", "-q"])
                    subprocess.run(cmd, check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
