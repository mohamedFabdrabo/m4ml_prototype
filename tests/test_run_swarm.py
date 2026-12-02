import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_swarm, swarm_network_sampler


LOG = """\
2026-11-09T16:10:18Z [M4ML] Flower run CLI started
Number of rounds: 2
configure_train: Sampled 1 nodes (out of 2)
Aggregated MetricRecord: {'train_loss': 1.0}
Aggregated MetricRecord: {'eval_loss': 0.8, 'eval_acc': 0.5}
configure_train: Sampled 1 nodes (out of 2)
Aggregated MetricRecord: {'train_loss': 0.5}
Aggregated MetricRecord: {'eval_loss': 0.4, 'eval_acc': 0.9}
2026-11-09T16:16:41Z [M4ML] Flower run CLI exited with code 0
"""


def result(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


class SamplerTests(unittest.TestCase):
    @patch.dict("os.environ", {"SAMPLER_NODE": "mon6"})
    @patch("experiments.swarm_network_sampler.emit")
    @patch("experiments.swarm_network_sampler.docker_get")
    def test_only_samples_matching_running_stack_services(self, get, emit):
        get.side_effect = [
            [
                {"Id": "a", "State": "running", "Names": ["/client"],
                 "Labels": {"com.docker.swarm.service.name": "minst_super_node_25"}},
                {"Id": "b", "State": "running",
                 "Labels": {"com.docker.swarm.service.name": "other_super_node_25"}},
                {"Id": "c", "State": "exited",
                 "Labels": {"com.docker.swarm.service.name": "minst_super_node_25"}},
            ],
            {"networks": {"eth0": {"rx_bytes": 11, "tx_bytes": 22},
                          "eth1": {"rx_bytes": 2, "tx_bytes": 3}}},
        ]
        swarm_network_sampler.sample("minst", {"super_node_25"})
        self.assertEqual(get.call_count, 2)
        self.assertEqual(emit.call_args.args, ("sample",))
        self.assertEqual(emit.call_args.kwargs["received_bytes"], 13)
        self.assertEqual(emit.call_args.kwargs["sent_bytes"], 25)

    def test_sampler_logs_report_errors_and_wrong_nodes(self):
        lines = [
            json.dumps({"kind": "ready", "node": "mon6"}),
            json.dumps({"kind": "sample", "node": "mon6", "timestamp": 10,
                        "service": "super_node_25", "container_id": "id",
                        "container": "client", "received_bytes": 1, "sent_bytes": 2}),
            json.dumps({"kind": "sample", "node": "mon5"}),
            json.dumps({"kind": "error", "node": "mon6", "message": "socket unavailable"}),
        ]
        samples, errors, ready = run_swarm.parse_sampler_logs("mon6", "\n".join(lines), ["super_node_25"])
        self.assertTrue(ready)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["node"], "mon6")
        self.assertEqual(len(errors), 2)

    @patch("experiments.run_swarm.docker")
    def test_sampler_is_pinned_and_has_docker_socket_without_gpu(self, docker):
        run_swarm.start_sampler("sample", "mon6", "minst", ["super_node_25"], "node:v2.0", 1)
        args = docker.call_args.args
        self.assertIn("node.hostname==mon6", args)
        self.assertIn("type=bind,source=/var/run/docker.sock,target=/var/run/docker.sock,readonly", args)
        self.assertIn("NVIDIA_VISIBLE_DEVICES=void", args)


class ParticipationTests(unittest.TestCase):
    def test_reports_partial_client_availability(self):
        self.assertTrue(run_swarm.participation(LOG, 2, 2)["all_clients_available_each_round"])
        incomplete = LOG.replace("(out of 2)", "(out of 1)", 1)
        self.assertFalse(run_swarm.participation(incomplete, 2, 2)["all_clients_available_each_round"])
        self.assertFalse(run_swarm.participation(LOG, 2, 3)["all_clients_available_each_round"])

    def test_staged_override_delays_clients_and_superlink_only(self):
        services = ["superlink", "monitor", "super_node_0", "toxiproxy_side_car"]
        initial = run_swarm.staged_override(services, 0)
        final = run_swarm.staged_override(services, 1)
        self.assertIn("super_node_0:\n    deploy:\n      replicas: 0", initial)
        self.assertIn("superlink:\n    deploy:\n      replicas: 1", final)
        self.assertNotIn("toxiproxy_side_car:", initial)


class CollectionTests(unittest.TestCase):
    def make_sampler_log(self, node, entries):
        lines = [json.dumps({"kind": "ready", "node": node})]
        for service in entries:
            lines.append(json.dumps({
                "kind": "sample", "node": node, "service": service,
                "timestamp": 100, "container_id": service, "container": service,
                "received_bytes": 10, "sent_bytes": 20,
            }))
        return "\n".join(lines)

    def test_summary_only_skips_other_service_logs_but_keeps_failure_reporting(self):
        services = ["superlink", "monitor", "super_node_0"]
        log = LOG.replace("(out of 2)", "(out of 1)").replace(
            "Aggregated MetricRecord: {'train_loss': 1.0}",
            "[ROUND 1/2]\naggregate_train: Received 0 results and 1 failures\n"
            "Aggregated MetricRecord: {'train_loss': 1.0}",
        )
        calls = []

        def fake_docker(*args, **kwargs):
            calls.append(args)
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs") and args[-1] == "minst_superlink":
                return result(log)
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            output = Path(directory) / "run"
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log",
                       return_value=result(self.make_sampler_log("mon5", services))):
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5"}, 1, 90, 101, [],
                                               summary_only=True)
            self.assertFalse(ok)
            self.assertIn("failed client replies", " ".join(errors))
            self.assertEqual([args[-1] for args in calls if args[:2] == ("service", "logs")],
                             ["minst_superlink"])
            self.assertFalse((output / "logs/super_node_0.log").exists())
            self.assertFalse((output / "logs/monitor.log").exists())
            for name in ("metrics.csv", "network_stats.csv", "network_summary.json",
                         "training_summary.json", "logs/superlink.log", "logs/sampler_mon5.log"):
                self.assertTrue((output / name).exists(), name)
            status = json.loads((output / "status.json").read_text())
            self.assertEqual(status["status"], "partial")
            self.assertEqual(status["service_log_scope"], "superlink_only")

    def test_real_command_timeout_preserves_output(self):
        response = run_swarm.capture_result(
            run_swarm.command,
            [sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(5)"],
            timeout=0.5,
        )
        self.assertNotEqual(response.returncode, 0)
        self.assertEqual(response.stdout, "partial\n")
        self.assertIn("timed out", response.stderr)

    def test_collects_both_nodes_and_marks_incomplete_participation(self):
        services = ["superlink", "super_node_0", "super_node_1"]
        sample_logs = {
            "sampler5": self.make_sampler_log("mon5", ["superlink", "super_node_0"]),
            "sampler6": self.make_sampler_log("mon6", ["super_node_1"]),
        }

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "ps") and "--format" in args:
                tasks = [
                    {"DesiredState": "Running", "Node": "mon5", "Name": "minst_super_node_0.1"},
                    {"DesiredState": "Running", "Node": "mon6", "Name": "minst_super_node_1.1"},
                ]
                return result("\n".join(json.dumps(task) for task in tasks))
            if args[:2] == ("stack", "ps"):
                return result("tasks")
            if args[:2] == ("service", "logs"):
                return result(LOG if args[-1] == "minst_superlink" else "client log")
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        def fake_sampler_log(name):
            return result(sample_logs[name])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log", side_effect=fake_sampler_log):
                output = Path(directory) / "run"
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5", "mon6": "sampler6"}, 1, 90, 101, [])
                self.assertTrue(ok, errors)
                status = json.loads((output / "status.json").read_text())
                self.assertEqual(status["status"], "collected")
                self.assertEqual(status["service_log_scope"], "all")
                self.assertTrue((output / "logs/super_node_0.log").exists())
                with (output / "network_stats.csv").open() as file:
                    self.assertEqual({row["node"] for row in csv.DictReader(file)}, {"mon5", "mon6"})

                output = Path(directory) / "summary"
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5", "mon6": "sampler6"}, 1, 90, 101, [],
                                               summary_only=True)
                self.assertTrue(ok, errors)
                self.assertEqual(json.loads((output / "status.json").read_text())["status"], "collected")

                sample_logs["sampler6"] = self.make_sampler_log("mon6", [])
                output = Path(directory) / "incomplete"
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5", "mon6": "sampler6"}, 1, 90, 101, [],
                                               summary_only=True)
                self.assertFalse(ok)
                self.assertIn("super_node_1", json.loads(
                    (output / "network_summary.json").read_text())["missing_services"])
                self.assertIn("Network sampling incomplete", " ".join(errors))

    def test_client_cuda_failure_is_reported_despite_completed_rounds(self):
        services = ["superlink", "super_node_0"]
        log = LOG.replace("(out of 2)", "(out of 1)")
        sampler = self.make_sampler_log("mon5", services)

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs"):
                return result(log if args[-1] == "minst_superlink"
                              else "[M4ML] Client train task failed: CUDA is unavailable")
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log", return_value=result(sampler)):
                output = Path(directory) / "run"
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5"}, 1, 90, 101, [])
                self.assertFalse(ok)
                self.assertIn("CUDA is unavailable", " ".join(errors))
                status = json.loads((output / "status.json").read_text())
                self.assertTrue(status["training_completed"])
                self.assertEqual(status["status"], "partial")

    def test_client_log_timeout_preserves_partial_output_and_other_results(self):
        services = ["super_node_0", "superlink", "super_node_1"]
        log = LOG
        sampler = self.make_sampler_log("mon5", services)
        calls = []

        def fake_docker(*args, **kwargs):
            calls.append(args)
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs"):
                if args[-1] == "minst_super_node_0":
                    try:
                        raise subprocess.TimeoutExpired(args, 60, output=b"partial client log\n",
                                                        stderr=b"worker stalled")
                    except subprocess.TimeoutExpired as exc:
                        raise RuntimeError("client log timed out") from exc
                return result(log if args[-1] == "minst_superlink" else "other client log")
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            output = Path(directory) / "run"
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log", return_value=result(sampler)):
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5"}, 1, 90, 101, [])
            self.assertFalse(ok)
            self.assertIn("client log timed out", " ".join(errors))
            self.assertIn("partial client log", (output / "logs/super_node_0.log").read_text())
            self.assertIn("worker stalled", (output / "logs/super_node_0.log").read_text())
            self.assertEqual((output / "logs/super_node_1.log").read_text(), "other client log")
            self.assertTrue((output / "metrics.csv").exists())
            self.assertTrue((output / "network_stats.csv").exists())
            status = json.loads((output / "status.json").read_text())
            self.assertEqual(status["status"], "partial")
            self.assertTrue(status["training_completed"])
            log_calls = [call[-1] for call in calls if call[:2] == ("service", "logs")]
            self.assertEqual(log_calls[0], "minst_superlink")

    def test_sampler_timeout_still_collects_training_and_other_samples(self):
        services = ["superlink", "super_node_0", "super_node_1"]
        sampler5 = self.make_sampler_log("mon5", ["superlink", "super_node_0"])
        sampler6 = self.make_sampler_log("mon6", ["super_node_1"])

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs"):
                return result(LOG if args[-1] == "minst_superlink" else "")
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        def fake_sampler_log(name):
            if name == "sampler6":
                try:
                    raise subprocess.TimeoutExpired([name], 30, output=sampler6.encode())
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("sampler timed out") from exc
            return result(sampler5)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            output = Path(directory) / "run"
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log", side_effect=fake_sampler_log):
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5", "mon6": "sampler6"}, 1, 90, 101, [])
            self.assertFalse(ok)
            self.assertIn("Network sampling incomplete", " ".join(errors))
            self.assertIn("sampler timed out", (output / "network_summary.json").read_text())
            with (output / "network_stats.csv").open() as file:
                self.assertEqual({row["node"] for row in csv.DictReader(file)}, {"mon5", "mon6"})
            self.assertTrue(json.loads((output / "status.json").read_text())["training_completed"])

    def test_server_log_failure_marks_training_unverified_but_keeps_network(self):
        services = ["superlink", "super_node_0"]

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs"):
                return result(code=1) if args[-1] == "minst_superlink" else result("client")
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            output = Path(directory) / "run"
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log",
                       return_value=result(self.make_sampler_log("mon5", services))):
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5"}, 1, 90, 101, [])
            self.assertFalse(ok)
            self.assertIn("Could not collect superlink logs: exit code 1", errors)
            self.assertFalse(json.loads((output / "status.json").read_text())["training_completed"])
            self.assertTrue((output / "network_stats.csv").exists())
            self.assertEqual((output / "logs/super_node_0.log").read_text(), "client")

    def test_interrupted_client_collection_keeps_core_results_and_partial_status(self):
        services = ["superlink", "super_node_0"]

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs"):
                if args[-1] == "minst_superlink":
                    return result(LOG.replace("(out of 2)", "(out of 1)"))
                raise KeyboardInterrupt
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            output = Path(directory) / "run"
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log",
                       return_value=result(self.make_sampler_log("mon5", services))):
                with self.assertRaises(KeyboardInterrupt):
                    run_swarm.collect(path, "services: {}", output, "minst", services,
                                      {"mon5": "sampler5"}, 1, 90, 101, [])
            self.assertEqual(json.loads((output / "status.json").read_text())["status"], "partial")
            self.assertTrue((output / "training_summary.json").exists())
            self.assertTrue((output / "network_stats.csv").exists())

    def test_failed_aggregation_marks_completed_training_partial(self):
        services = ["superlink", "super_node_0", "super_node_1"]
        log = LOG.replace("Aggregated MetricRecord: {'train_loss': 1.0}",
                          "[ROUND 1/2]\naggregate_train: Received 1 results and 1 failures\n"
                          "Aggregated MetricRecord: {'train_loss': 1.0}")

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs"):
                return result(log if args[-1] == "minst_superlink" else "")
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            output = Path(directory) / "run"
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log",
                       return_value=result(self.make_sampler_log("mon5", services))):
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5"}, 1, 90, 101, [])
            self.assertFalse(ok)
            self.assertIn("failed client replies", " ".join(errors))
            training = json.loads((output / "training_summary.json").read_text())
            self.assertEqual(training["aggregation_failures"],
                             [{"round": 1, "phase": "train", "results": 1, "failures": 1}])
            self.assertTrue(json.loads((output / "status.json").read_text())["training_completed"])

    def test_historical_unsampled_placement_and_samples_after_cutoff(self):
        services = ["superlink", "super_node_0"]
        log = LOG.replace("(out of 2)", "(out of 1)")
        sampler = self.make_sampler_log("mon5", services)
        late = json.dumps({
            "kind": "sample", "node": "mon5", "service": "super_node_0",
            "timestamp": 102, "container_id": "super_node_0", "container": "client",
            "received_bytes": 100, "sent_bytes": 200,
        })

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "ps") and "--format" in args:
                return result(json.dumps({"DesiredState": "Shutdown", "Node": "mon6",
                                          "Name": "minst_super_node_0.1"}))
            if args[:2] == ("stack", "ps"):
                return result("")
            if args[:2] == ("service", "logs"):
                return result(log if args[-1] == "minst_superlink" else "")
            if args[:2] == ("service", "ps"):
                return result("Running 1 second ago\n")
            raise AssertionError(args)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("experiments.run_swarm.docker", side_effect=fake_docker), \
                 patch("experiments.run_swarm.sampler_log", return_value=result(sampler + "\n" + late)):
                output = Path(directory) / "run"
                ok, errors = run_swarm.collect(path, "services: {}", output, "minst", services,
                                               {"mon5": "sampler5"}, 1, 90, 101, [])
                self.assertFalse(ok)
                self.assertIn("ran on unsampled node mon6", " ".join(errors))
                with (output / "network_stats.csv").open() as file:
                    self.assertTrue(all(float(row["timestamp"]) <= 101 for row in csv.DictReader(file)))
                summary = json.loads((output / "network_summary.json").read_text())
                client = next(c for c in summary["containers"] if c["service"] == "super_node_0")
                self.assertEqual(client["received_bytes"], 10)


class LifecycleTests(unittest.TestCase):
    @patch("experiments.run_swarm.collect", return_value=(True, []))
    @patch("experiments.run_swarm.wait_for_samplers")
    @patch("experiments.run_swarm.start_sampler")
    @patch("experiments.run_swarm.validate_nodes")
    @patch("experiments.run_swarm.validate_staged_services")
    @patch("experiments.run_swarm.configured_services", return_value=["superlink", "super_node_0"])
    @patch("experiments.run_swarm.docker")
    def test_summary_only_flag_reaches_collection(self, docker, _services, _stage, _nodes,
                                                  _start, _wait, collect):
        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "config"):
                return result("config")
            if args[:2] == ("stack", "ls"):
                return result("")
            if args[:2] in {("stack", "deploy"), ("stack", "rm"), ("service", "rm")}:
                return result("")
            if args[:2] == ("service", "logs"):
                return result("[M4ML] Flower run CLI exited with code 0")
            raise AssertionError(args)

        docker.side_effect = fake_docker
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("sys.argv", ["run_swarm.py", "-f", str(path), "--nodes", "mon5",
                                    "--summary-only", "-o", str(Path(directory) / "results")]):
                self.assertEqual(run_swarm.main(), 0)
        self.assertTrue(collect.call_args.kwargs["summary_only"])

    @patch("experiments.run_swarm.time.sleep")
    @patch("experiments.run_swarm.collect", return_value=(True, []))
    @patch("experiments.run_swarm.wait_for_samplers")
    @patch("experiments.run_swarm.start_sampler")
    @patch("experiments.run_swarm.validate_nodes")
    @patch("experiments.run_swarm.validate_staged_services")
    @patch("experiments.run_swarm.configured_services", return_value=["superlink", "super_node_0"])
    @patch("experiments.run_swarm.docker")
    def test_transient_log_poll_timeout_does_not_stop_run(self, docker, _services, _stage, _nodes,
                                                         _start, _wait, collect, _sleep):
        polls = 0

        def fake_docker(*args, **kwargs):
            nonlocal polls
            if args[:2] == ("stack", "config"):
                return result("config")
            if args[:2] == ("stack", "ls"):
                return result("")
            if args[:2] in {("stack", "deploy"), ("stack", "rm"), ("service", "rm")}:
                return result("")
            if args[:2] == ("service", "logs"):
                polls += 1
                if polls == 1:
                    raise RuntimeError("log poll timed out")
                return result("[M4ML] Flower run CLI exited with code 0")
            raise AssertionError(args)

        docker.side_effect = fake_docker
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("sys.argv", ["run_swarm.py", "-f", str(path), "--nodes", "mon5",
                                    "-o", str(Path(directory) / "results")]):
                self.assertEqual(run_swarm.main(), 0)
        self.assertEqual(polls, 2)
        collect.assert_called_once()

    @patch("experiments.run_swarm.validate_staged_services")
    @patch("experiments.run_swarm.configured_services", return_value=["superlink", "super_node_0"])
    @patch("experiments.run_swarm.docker")
    def test_refuses_to_replace_an_existing_stack(self, docker, _services, _validate):
        docker.side_effect = [result("version: '3.8'\n"), result("minst\n")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("sys.argv", ["run_swarm.py", "-f", str(path), "--nodes", "mon5"]):
                with self.assertRaisesRegex(RuntimeError, "already exists"):
                    run_swarm.main()
        self.assertFalse(any(call.args[:2] == ("stack", "rm") for call in docker.call_args_list))

    @patch("experiments.run_swarm.validate_nodes")
    @patch("experiments.run_swarm.validate_staged_services")
    @patch("experiments.run_swarm.configured_services", return_value=["superlink", "super_node_0"])
    @patch("experiments.run_swarm.start_sampler")
    @patch("experiments.run_swarm.docker")
    def test_cleans_up_sampler_if_second_node_fails_before_deploy(self, docker, start, _services, _stage, _nodes):
        start.side_effect = [None, RuntimeError("worker unavailable")]
        docker.side_effect = [result("config"), result(""), result("removed")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("sys.argv", ["run_swarm.py", "-f", str(path), "--nodes", "mon5", "mon6",
                                    "-o", str(Path(directory) / "results")]):
                self.assertEqual(run_swarm.main(), 1)
        commands = [call.args[:2] for call in docker.call_args_list]
        self.assertIn(("service", "rm"), commands)
        self.assertNotIn(("stack", "deploy"), commands)
        self.assertNotIn(("stack", "rm"), commands)

    @patch("experiments.run_swarm.collect", return_value=(True, []))
    @patch("experiments.run_swarm.wait_for_toxics")
    @patch("experiments.run_swarm.wait_for_samplers")
    @patch("experiments.run_swarm.start_sampler")
    @patch("experiments.run_swarm.validate_nodes")
    @patch("experiments.run_swarm.validate_staged_services")
    @patch("experiments.run_swarm.configured_services",
           return_value=["superlink", "super_node_0", "toxiproxy_side_car"])
    @patch("experiments.run_swarm.docker")
    def test_stages_profile_before_clients_and_cleans_up(self, docker, _services, _stage, _nodes,
                                                         _start, _wait_samplers, wait_toxics, _collect):
        stages = []

        def fake_docker(*args, **kwargs):
            if args[:2] == ("stack", "config"):
                return result("config")
            if args[:2] == ("stack", "ls"):
                return result("")
            if args[:2] == ("stack", "deploy"):
                overlay = Path(args[args.index("-c", args.index("-c") + 1) + 1])
                stages.append(overlay.read_text())
                return result("")
            if args[:2] == ("service", "logs"):
                return result("[M4ML] Flower run CLI exited with code 0")
            if args[:2] in {("stack", "rm"), ("service", "rm")}:
                return result("removed")
            raise AssertionError(args)

        docker.side_effect = fake_docker
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stack.yaml"
            path.write_text("services: {}\n")
            with patch("sys.argv", ["run_swarm.py", "-f", str(path), "--nodes", "mon5",
                                    "-o", str(Path(directory) / "results")]):
                self.assertEqual(run_swarm.main(), 0)
        self.assertIn("replicas: 0", stages[0])
        self.assertIn("replicas: 1", stages[1])
        wait_toxics.assert_called_once()
        commands = [call.args[:2] for call in docker.call_args_list]
        self.assertIn(("stack", "rm"), commands)
        self.assertIn(("service", "rm"), commands)


if __name__ == "__main__":
    unittest.main()
