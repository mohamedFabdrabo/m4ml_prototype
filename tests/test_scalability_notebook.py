import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments/analysis/scalability.ipynb"


def notebook_functions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {}
    source = "".join(notebook["cells"][1]["source"])
    exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    return namespace


class ScalabilityNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = notebook_functions()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "m4ml" / "minst20" / "run1"
        self.run.mkdir(parents=True)

    def write_json(self, name, data):
        (self.run / name).write_text(json.dumps(data), encoding="utf-8")

    def create_run(self, proxy=False):
        self.write_json("status.json", {
            "status": "collected",
            "training_completed": True,
            "started_at": "2026-01-01T00:00:00+00:00",
            "collected_at": "2026-01-01T00:01:10+00:00",
            "traffic_metrics": "sampled_lower_bounds",
            "errors": [],
        })
        self.write_json("training_summary.json", {
            "flower_elapsed_s": 60, "strategy_elapsed_s": 55, "finished_rounds": 2,
        })
        services = {
            "superlink": {"volumes": ["datasets/mnist-partitions/test:/data"]},
            "super_node_0": {},
            "super_node_1": {},
        }
        if proxy:
            services["toxiproxy"] = {}
        self.write_json("compose.config.yaml", {"services": services})
        containers = [
            {"service": "superlink", "received_bytes": 100, "sent_bytes": 200},
            {"service": "super_node_0", "received_bytes": 10, "sent_bytes": 20},
            {"service": "super_node_1", "received_bytes": 30, "sent_bytes": 40},
        ]
        self.write_json("network_summary.json", {
            "containers": containers, "missing_services": [],
            "counter_reset_container_ids": [], "sampling_errors": [],
        })
        (self.run / "metrics.csv").write_text(
            "round,eval_acc,global_eval_acc\n2,0.8,0.9\n1,0.6,0.7\n",
            encoding="utf-8",
        )
        return containers

    def test_extracts_metrics_and_distinguishes_times(self):
        self.create_run()
        results = self.functions["crawl_runs"](self.root)
        self.assertEqual(len(results), 1)
        row = results.iloc[0]
        self.assertEqual((row["system"], row["case"], row["run_id"]), ("m4ml", "minst20", "run1"))
        self.assertEqual(row["dataset"], "mnist")
        self.assertEqual(row["clients_configured"], 2)
        self.assertEqual(row["supernodes_sampled"], 2)
        self.assertEqual((row["collection_elapsed_s"], row["flower_elapsed_s"], row["strategy_elapsed_s"]), (70, 60, 55))
        self.assertFalse(row["proxy_enabled"])
        self.assertFalse(row["noise_enabled"])
        self.assertEqual((row["superlink_received_bytes"], row["superlink_sent_bytes"], row["superlink_total_bytes"]), (100, 200, 300))
        self.assertEqual((row["supernode_avg_received_bytes"], row["supernode_avg_sent_bytes"], row["supernode_avg_total_bytes"]), (20, 30, 50))
        self.assertEqual((row["client_accuracy"], row["global_accuracy"], row["global_accuracy_round"]), (0.8, 0.9, 2))
        self.assertEqual(row["crawler_warnings"], [])

    def test_unknown_noise_and_duplicate_container_samples(self):
        containers = self.create_run(proxy=True)
        containers.append({"service": "super_node_0", "received_bytes": 100, "sent_bytes": 200})
        self.write_json("network_summary.json", {"containers": containers})
        row = self.functions["crawl_run"](self.run, self.root)
        self.assertTrue(row["proxy_enabled"])
        self.assertIsNone(row["noise_enabled"])
        self.assertIsNone(row["supernode_avg_total_bytes"])
        self.assertTrue(any("multiple containers" in warning for warning in row["crawler_warnings"]))

    def test_missing_and_invalid_files_are_visible(self):
        (self.run / "status.json").write_text("{", encoding="utf-8")
        row = self.functions["crawl_run"](self.run, self.root)
        self.assertIsNone(row["clients_configured"])
        self.assertIsNone(row["supernodes_sampled"])
        self.assertIsNone(row["noise_enabled"])
        self.assertIsNone(row["client_accuracy"])
        self.assertTrue(any("status.json" in warning for warning in row["crawler_warnings"]))
        self.assertTrue(any("network_summary.json" in warning for warning in row["crawler_warnings"]))

    def test_comparison_plots_keep_each_series_separate(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd

        base = {
            "status": "collected", "training_completed": True,
            "configured_rounds": 20, "clients_configured": 5,
            "superlink_total_bytes": 1e9, "supernode_avg_total_bytes": 2e9,
        }
        rows = [
            {**base, "system": system, "dataset": dataset, "run_condition": condition,
             "flower_elapsed_s": 100 + 10 * i}
            for i, (system, dataset, condition) in enumerate(
                (s, d, c) for s in ("flower", "m4ml")
                for d in ("mnist", "cifar100") for c in ("Normal", "Noisy")
            )
        ]
        rows.append({**rows[0], "flower_elapsed_s": 120})
        rows.append({**rows[0], "flower_elapsed_s": 140, "status": "partial",
                     "superlink_total_bytes": 4e9, "supernode_avg_total_bytes": 5e9})
        rows.append({**rows[0], "flower_elapsed_s": 10, "status": "partial",
                     "training_completed": False})
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][5]["source"])
        namespace = {"runs": pd.DataFrame(rows)}
        self.addCleanup(plt.close, "all")
        with patch.object(plt, "show"):
            exec(compile(source, str(NOTEBOOK), "exec"), namespace)
            normal = plt.gcf()
            namespace["plot_comparisons"](namespace["runs"], ["Noisy"])
            noisy = plt.gcf()
            namespace["plot_comparisons"](namespace["runs"], ["Normal", "Noisy"])
            combined = plt.gcf()
        self.assertEqual([len(ax.lines) for ax in normal.axes], [4, 4, 4])
        self.assertEqual([len(ax.lines) for ax in noisy.axes], [4, 4, 4])
        self.assertEqual([len(ax.lines) for ax in combined.axes], [8, 8, 8])
        lines = {line.get_label(): list(line.get_ydata()) for line in combined.axes[0].lines}
        self.assertEqual(lines["MNIST - Normal - FLOWER"], [120])
        self.assertEqual(lines["MNIST - Noisy - FLOWER"], [110])
        self.assertEqual(lines["CIFAR100 - Noisy - M4ML"], [170])
        self.assertEqual(combined.axes[0].get_xlabel(), "Number of clients")
        self.assertEqual(combined.axes[0].get_ylabel(), "Flower CLI completion time (seconds)")
        traffic = {line.get_label(): list(line.get_ydata()) for line in combined.axes[1].lines}
        self.assertEqual(traffic["MNIST - Normal - FLOWER"], [2])
        for axis in combined.axes:
            self.assertIn("Partial run", axis.get_legend_handles_labels()[1])


if __name__ == "__main__":
    unittest.main()
