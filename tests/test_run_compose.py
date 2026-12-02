import csv
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_compose


LOG = """\
superlink | 2026-11-09T16:10:18.000Z [M4ML] Flower run CLI started
superlink | 2026-11-09T16:12:53.105Z [M4ML] ServerApp starting: algorithm=FedAvg, rounds=2, fraction_train=0.8, proximal_mu=0.0
superlink | 2026-11-09T16:12:53.105Z Number of rounds: 2
superlink | 2026-11-09T16:12:53.105Z Initial global evaluation results: {'eval_loss': 2.0, 'eval_acc': 0.1}
superlink | 2026-11-09T16:12:53.105Z Aggregated MetricRecord: {'train_loss': 1.0}
superlink | 2026-11-09T16:12:53.105Z Aggregated MetricRecord: {'eval_loss': 0.8, 'eval_acc': 0.5}
superlink | 2026-11-09T16:12:53.105Z [M4ML] Global evaluation completed: round=1, examples=10000, loss=0.7, accuracy=0.6, elapsed=0.1s
superlink | 2026-11-09T16:12:53.105Z Aggregated MetricRecord: {'train_loss': 0.5}
superlink | 2026-11-09T16:12:53.105Z Aggregated MetricRecord: {'eval_loss': 0.4, 'eval_acc': 0.9}
superlink | 2026-11-09T16:16:40.000Z [M4ML] ServerApp strategy completed in 378.9s; saving final model
superlink | 2026-11-09T16:16:41.000Z [M4ML] Flower run CLI exited with code 0
"""


class TrainingTests(unittest.TestCase):
    def test_progress_displays_last_logged_round_or_waiting(self):
        output = io.StringIO()
        with patch("sys.stdout", output):
            run_compose.report_progress("no output", 31)
            run_compose.report_progress("\x1b[92m[ROUND 4/20]\x1b[0m", 61)
        self.assertIn("31s elapsed, no round logged yet", output.getvalue())
        self.assertIn("61s elapsed, last logged round 4/20", output.getvalue())
        self.assertIn("may be buffered", output.getvalue())

    def test_extracts_algorithm_and_does_not_invent_round_timing(self):
        parsed = run_compose.parse_training(LOG)
        self.assertEqual(parsed["algorithm"], "FedAvg")
        self.assertEqual(parsed["proximal_mu"], 0.0)
        self.assertEqual(parsed["finished_rounds"], 2)
        self.assertEqual(parsed["flower_elapsed_s"], 383.0)
        self.assertEqual(parsed["strategy_elapsed_s"], 378.9)
        self.assertEqual(parsed["rounds"][2]["eval_acc"], 0.9)
        self.assertEqual(parsed["rounds"][1]["global_eval_acc"], 0.6)
        self.assertTrue(all("elapsed_s" not in row for row in parsed["rounds"]))

    def test_partial_and_failed_runs_are_not_complete(self):
        self.assertIsNone(run_compose.parse_training(LOG.replace("code 0", "code 1"))["finished_rounds"])
        self.assertIsNone(run_compose.parse_training(LOG.replace("'train_loss': 0.5", "'other': 0.5"))["finished_rounds"])

    def test_serverapp_failure_is_reported_even_when_cli_exits_zero(self):
        error = "FileNotFoundError('Directory partition_eval/partition_5 is invalid')"
        log = (
            "[M4ML] Global evaluation failed: round=0, error=" + error + "\n"
            "[M4ML] ServerApp failed during strategy.start: " + error + "\n"
            "[M4ML] Flower run CLI exited with code 0\n"
        )
        parsed = run_compose.parse_training(log)
        self.assertEqual(parsed["cli_exit_code"], 0)
        self.assertIsNone(parsed["finished_rounds"])
        self.assertEqual(parsed["serverapp_errors"], ["round=0, error=" + error, error])

    def test_old_algorithm_marker(self):
        parsed = run_compose.parse_training(LOG.replace(
            "ServerApp starting: algorithm=FedAvg, rounds=2, fraction_train=0.8, proximal_mu=0.0",
            "Algorithm: FedProx; proximal_mu=1.0",
        ))
        self.assertEqual((parsed["algorithm"], parsed["proximal_mu"]), ("FedProx", 1.0))

    def test_seed_is_recorded_when_present(self):
        self.assertIsNone(run_compose.parse_training(LOG)["seed"])
        log = LOG.replace("fraction_train=0.8, proximal_mu=0.0",
                          "fraction_train=0.8, seed=42, proximal_mu=0.0")
        self.assertEqual(run_compose.parse_training(log)["seed"], 42)


class NetworkTests(unittest.TestCase):
    def test_same_service_measurement_and_missing_or_reset_reporting(self):
        sample = {"timestamp": 10, "service": "superlink", "container_id": "a",
                  "container": "sl", "received_bytes": 100, "sent_bytes": 200}
        later = {**sample, "timestamp": 12, "received_bytes": 10, "sent_bytes": 220}
        result = run_compose.summarize_network(
            [sample, later], ["superlink", "super_node_0"], 15, 1, {"sample failed"}
        )
        self.assertEqual(result["missing_services"], ["super_node_0"])
        self.assertEqual(result["counter_reset_container_ids"], ["a"])
        self.assertEqual(result["containers"][0]["sample_age_at_collection_s"], 3)
        self.assertNotIn("total_bytes", result)
        self.assertEqual(result["sampling_errors"], ["sample failed"])

    @patch("experiments.run_compose.UnixHTTPConnection")
    def test_reads_raw_counters_for_every_interface(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({
            "networks": {
                "eth0": {"rx_bytes": 123, "tx_bytes": 456},
                "eth1": {"rx_bytes": 7, "tx_bytes": 8},
            }
        }).encode()
        self.assertEqual(run_compose.container_stats("/socket", "abc"), (130, 464))
        connection.return_value.request.assert_called_once_with(
            "GET", "/v1.41/containers/abc/stats?stream=false&one-shot=true"
        )
        connection.return_value.close.assert_called_once()

    @patch("experiments.run_compose.UnixHTTPConnection")
    def test_missing_counters_are_errors(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b"{}"
        with self.assertRaisesRegex(RuntimeError, "no network counters"):
            run_compose.container_stats("/socket", "abc")

    @patch("experiments.run_compose.container_stats", return_value=(99, 123))
    @patch("experiments.run_compose.compose")
    def test_sampler_supports_json_array_and_json_lines(self, compose_mock, _stats):
        entry = {"Service": "superlink", "State": "running", "ID": "abc", "Name": "sl"}
        for listing in (json.dumps([entry]), json.dumps(entry) + "\n"):
            sampler = run_compose.NetworkSampler(Path("compose.yaml"), "/socket", ["superlink"], 1)
            compose_mock.return_value = subprocess.CompletedProcess([], 0, listing, "")
            with patch.object(sampler.stop_event, "wait", side_effect=lambda _: sampler.stop_event.set()):
                sampler.run()
            self.assertEqual(sampler.samples[0]["sent_bytes"], 123)
            self.assertFalse(sampler.errors)


class ResultTests(unittest.TestCase):
    def test_prepare_output_directory_rejects_files_and_preserves_existing_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "existing"
            parent.mkdir()
            marker = parent / "keep.txt"
            marker.write_text("keep")
            run_compose.prepare_output_directory(parent / "new" / "runs")
            self.assertTrue((parent / "new" / "runs").is_dir())
            self.assertEqual(marker.read_text(), "keep")
            with self.assertRaises(NotADirectoryError):
                run_compose.prepare_output_directory(marker / "child")

    @patch("experiments.run_compose.compose")
    def test_outputs_identical_schema_for_both_topologies(self, compose_mock):
        def fake_compose(_path, *args, **_kwargs):
            output = LOG if args[:3] == ("logs", "--no-color", "--timestamps") and args[-1] == "superlink" else ""
            return subprocess.CompletedProcess([], 0, output, "")

        compose_mock.side_effect = fake_compose
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "compose.yaml"
            path.write_text("services: {}\n")
            for name, services in (
                ("flower", ["superlink", "super_node_0"]),
                ("m4ml", ["superlink", "super_node_0", "rabbitmq", "monitor"]),
            ):
                sampler = run_compose.NetworkSampler(path, "/socket", services, 1)
                sampler.samples = [
                    {"timestamp": 100, "service": service, "container_id": service,
                     "container": service, "received_bytes": 10, "sent_bytes": 20}
                    for service in services
                ]
                out = Path(tmp) / name
                self.assertTrue(run_compose.save_results(path, out, 90, 101, services, sampler, None))
                summary = json.loads((out / "network_summary.json").read_text())
                self.assertEqual(len(summary["containers"]), len(services))
                self.assertEqual(json.loads((out / "status.json").read_text())["traffic_metrics"], "sampled_lower_bounds")
                with (out / "metrics.csv").open() as file:
                    self.assertEqual(next(csv.DictReader(file))["elapsed_s"], "")
                self.assertFalse((out / "prometheus.csv").exists())

    @patch("experiments.run_compose.compose")
    def test_missing_services_make_status_partial(self, compose_mock):
        compose_mock.side_effect = lambda _p, *args, **kw: subprocess.CompletedProcess(
            [], 0, LOG if args and args[0] == "logs" else "", ""
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "compose.yaml"
            path.write_text("services: {}\n")
            sampler = run_compose.NetworkSampler(path, "/socket", ["superlink"], 1)
            output = Path(tmp) / "out"
            self.assertFalse(run_compose.save_results(path, output, 90, 100, ["superlink"], sampler, None))
            self.assertEqual(json.loads((output / "status.json").read_text())["traffic_metrics"], "partial")

    @patch("experiments.run_compose.NetworkSampler")
    @patch("experiments.run_compose.docker_socket", return_value="/socket")
    @patch("experiments.run_compose.compose")
    def test_runner_starts_collects_and_cleans_up(self, compose_mock, _socket, sampler_class):
        calls = []

        def fake_compose(_path, *args, **_kwargs):
            calls.append(args)
            if args == ("config", "--services"):
                return subprocess.CompletedProcess(args, 0, "superlink\nsuper_node_0\n", "")
            if args and args[0] == "logs" and args[-1] == "superlink":
                return subprocess.CompletedProcess(args, 0, LOG, "")
            return subprocess.CompletedProcess(args, 0, "", "")

        compose_mock.side_effect = fake_compose
        sampler = sampler_class.return_value
        sampler.services = ["superlink", "super_node_0"]
        sampler.samples = [
            {"timestamp": 1, "service": service, "container_id": service,
             "container": service, "received_bytes": 1, "sent_bytes": 2}
            for service in sampler.services
        ]
        sampler.interval = 1
        sampler.errors = set()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "case.yaml"
            path.write_text("services: {}\n")
            with patch.object(run_compose, "ROOT", root), patch("sys.argv", ["run_compose.py", "-f", str(path)]):
                self.assertEqual(run_compose.main(), 0)
            output = next((root / "results/runs/manual").iterdir())
            self.assertTrue(json.loads((output / "status.json").read_text())["training_completed"])
        self.assertEqual(calls.count(("down", "--remove-orphans")), 2)
        self.assertIn(("up", "-d"), calls)
        sampler.start.assert_called_once()
        sampler.stop.assert_called_once()

    @patch("experiments.run_compose.NetworkSampler")
    @patch("experiments.run_compose.docker_socket", return_value="/socket")
    @patch("experiments.run_compose.compose")
    def test_runner_writes_custom_relative_and_absolute_output(self, compose_mock, _socket, sampler_class):
        def fake_compose(_path, *args, **_kwargs):
            output = ""
            if args == ("config", "--services"):
                output = "superlink\n"
            elif args and args[0] == "logs" and args[-1] == "superlink":
                output = LOG
            return subprocess.CompletedProcess(args, 0, output, "")

        compose_mock.side_effect = fake_compose
        sampler = sampler_class.return_value
        sampler.services = ["superlink"]
        sampler.samples = [
            {"timestamp": 1, "service": "superlink", "container_id": "id",
             "container": "superlink", "received_bytes": 1, "sent_bytes": 2}
        ]
        sampler.interval = 1
        sampler.errors = set()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "case.yaml"
            path.write_text("services: {}\n")
            for output_arg in ("custom/relative", str(root / "custom/absolute")):
                with self.subTest(output=output_arg):
                    with patch.object(run_compose, "ROOT", root), patch(
                        "sys.argv", ["run_compose.py", "-f", str(path), "-o", output_arg]
                    ):
                        self.assertEqual(run_compose.main(), 0)
                    output_parent = root / output_arg
                    run = next(output_parent.iterdir())
                    self.assertTrue((run / "metrics.csv").is_file())
                    self.assertTrue(json.loads((run / "status.json").read_text())["training_completed"])

    @patch("experiments.run_compose.NetworkSampler")
    @patch("experiments.run_compose.docker_socket", return_value="/socket")
    @patch("experiments.run_compose.compose")
    def test_startup_error_still_collects_and_cleans_up(self, compose_mock, _socket, sampler_class):
        calls = []

        def fake_compose(_path, *args, **_kwargs):
            calls.append(args)
            if args == ("config", "--services"):
                return subprocess.CompletedProcess(args, 0, "superlink\n", "")
            if args == ("up", "-d"):
                raise RuntimeError("startup timed out")
            return subprocess.CompletedProcess(args, 0, "", "")

        compose_mock.side_effect = fake_compose
        sampler = sampler_class.return_value
        sampler.services = ["superlink"]
        sampler.samples = []
        sampler.interval = 1
        sampler.errors = set()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "case.yaml"
            path.write_text("services: {}\n")
            with patch.object(run_compose, "ROOT", root), patch("sys.argv", ["run_compose.py", "-f", str(path)]):
                self.assertEqual(run_compose.main(), 1)
            output = next((root / "results/runs/manual").iterdir())
            status = json.loads((output / "status.json").read_text())
            self.assertIn("startup timed out", status["errors"])
            self.assertEqual(status["status"], "partial")
        self.assertEqual(calls.count(("down", "--remove-orphans")), 2)


if __name__ == "__main__":
    unittest.main()
