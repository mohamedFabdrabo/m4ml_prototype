import shutil
import subprocess
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCALABILITY = ROOT / "deploy/compose/scalability"


class FlowerSwarm90Tests(unittest.TestCase):
    def test_native_flower_matches_90_client_workload(self):
        baseline = yaml.safe_load((SCALABILITY / "m4ml/minst_90.yaml").read_text())
        flower = yaml.safe_load((SCALABILITY / "flower/minst_90.yaml").read_text())
        original_services = baseline["services"]
        services = flower["services"]
        expected_nodes = {f"super_node_{index}" for index in range(90)}
        self.assertEqual(set(services), expected_nodes | {"superlink"})
        self.assertEqual(flower["networks"], baseline["networks"])

        link = services["superlink"]
        original_link = original_services["superlink"]
        self.assertEqual(link["deploy"]["placement"], original_link["deploy"]["placement"])
        self.assertEqual(link["image"], original_link["image"])
        for key in ("FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION", "M4ML_NUM_CLASSES",
                    "M4ML_INPUT_CHANNELS", "M4ML_MIN_AVAILABLE_NODES"):
            self.assertEqual(link["environment"][key], original_link["environment"][key])
        self.assertEqual(link["environment"]["M4ML_MIN_AVAILABLE_NODES"], "90")
        self.assertEqual(link["volumes"], original_link["volumes"][:3])
        self.assertIn("flwr run . remote-deployment --stream", link["command"][2])
        self.assertIn("Flower run CLI exited with code", link["command"][2])

        for name in sorted(expected_nodes):
            with self.subTest(client=name):
                client = services[name]
                original = original_services[name]
                self.assertEqual(client["image"], original["image"])
                self.assertEqual(client["deploy"], original["deploy"])
                self.assertEqual(client["networks"], original["networks"])
                self.assertEqual(client["environment"]["NVIDIA_VISIBLE_DEVICES"], "all")
                self.assertEqual(client["environment"]["NVIDIA_DRIVER_CAPABILITIES"],
                                 original["environment"]["NVIDIA_DRIVER_CAPABILITIES"])
                self.assertEqual(client["volumes"], [
                    mount for mount in original["volumes"]
                    if ":/partition_train" in mount or ":/partition_eval" in mount
                ])
                self.assertIn("exec flower-supernode --insecure --superlink superlink:9092",
                              client["command"][2])

    @unittest.skipUnless(shutil.which("docker"), "Docker CLI is not installed")
    def test_stack_config_preserves_superlink_shell_variables(self):
        config = subprocess.run(
            ["docker", "stack", "config", "-c", str(SCALABILITY / "flower/minst_90.yaml")],
            check=True, capture_output=True, text=True,
        )
        script = yaml.safe_load(config.stdout)["services"]["superlink"]["command"][2]
        self.assertIn("superlink_pid=$!", script)
        self.assertIn("run_exit_code=$?", script)
        self.assertIn("Flower run CLI exited with code $run_exit_code", script)
        subprocess.run(["bash", "-n"], input=script, check=True, text=True)


if __name__ == "__main__":
    unittest.main()
