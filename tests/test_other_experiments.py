import json
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy/compose"
PROFILES = ROOT / "deploy/resources/toxic_profiles"
CASES = {
    "": "default",
    "_latency_downstream": "provisional-latency-downstream",
    "_timeout_downstream": "provisional-timeout-downstream",
    "_latency_upstream": "provisional-latency-upstream",
    "_reset_downstream": "provisional-reset-downstream",
}


class OtherExperimentTests(unittest.TestCase):
    def test_scenarios_match_scalability_workloads(self):
        for system in ("m4ml", "flower"):
            for suffix, profile in CASES.items():
                with self.subTest(system=system, profile=profile):
                    source = yaml.safe_load(
                        (COMPOSE / "scalability" / system / "minst_10.yaml").read_text()
                    )
                    path = COMPOSE / "other-experiments" / system / f"minst_10{suffix}.yaml"
                    text = path.read_text()
                    self.assertNotIn("TOXICS_PROFILE_DIR", text)
                    scenario = yaml.safe_load(text)
                    self.assertNotEqual(source["name"], scenario["name"])
                    mount = scenario["services"]["toxiproxy_side_car"]["volumes"]
                    self.assertEqual(
                        mount, [f"../../../resources/toxic_profiles/{profile}:/config/toxics:ro"]
                    )
                    scenario["services"]["toxiproxy_side_car"]["volumes"] = (
                        source["services"]["toxiproxy_side_car"]["volumes"]
                    )
                    self.assertEqual(source["services"], scenario["services"])
                    self.assertEqual(source["networks"], scenario["networks"])
                    self.assertEqual(source["volumes"], scenario["volumes"])
                    nodes = [name for name in scenario["services"] if name.startswith("super_node_")]
                    self.assertEqual(len(nodes), 10)

    def test_profiles_match_existing_numbered_toxics(self):
        for source, profile in (
            ("toxic1.json", "provisional-latency-downstream"),
            ("toxic2.json", "provisional-timeout-downstream"),
            ("toxic3.json", "provisional-latency-upstream"),
            ("toxic4.json", "provisional-reset-downstream"),
        ):
            with self.subTest(profile=profile):
                original = ROOT / "deploy/resources/toxic_extra" / source
                directory = PROFILES / profile
                self.assertEqual([p.name for p in directory.glob("*.json")], ["toxic.json"])
                self.assertEqual(
                    json.loads(original.read_text()),
                    json.loads((directory / "toxic.json").read_text()),
                )


if __name__ == "__main__":
    unittest.main()
