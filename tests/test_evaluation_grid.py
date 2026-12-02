import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


GRID_FILE = (Path(__file__).resolve().parents[1] / "benchmarks/baselines/"
             "quickstart-docker/quickstart_docker/server_app.py")


def load_grid_with_stubs():
    app = types.ModuleType("flwr.app")
    app.Message = app.RecordDict = app.ArrayRecord = app.ConfigRecord = object
    app.Context = app.MetricRecord = object
    app.MessageType = types.SimpleNamespace(EVALUATE="evaluate")
    serverapp = types.ModuleType("flwr.serverapp")
    serverapp.Grid = type("Grid", (), {})
    serverapp.ServerApp = MagicMock()
    serverapp.ServerApp.return_value.main.return_value = lambda function: function
    run = types.ModuleType("flwr.supercore.run")
    run.Run = object
    class FedAvgStub:
        def configure_train(self, server_round, arrays, config, grid):
            return []

        def aggregate_train(self, server_round, replies):
            return None, None

    strategy = types.ModuleType("flwr.serverapp.strategy")
    strategy.FedAvg = FedAvgStub
    timing_logger = MagicMock()
    task = MagicMock()
    task.log_timing = timing_logger
    modules = {
        "flwr": types.ModuleType("flwr"),
        "flwr.app": app,
        "flwr.serverapp": serverapp,
        "flwr.supercore": types.ModuleType("flwr.supercore"),
        "flwr.supercore.run": run,
        "flwr.serverapp.strategy": strategy,
        "torch": MagicMock(),
        "quickstart_docker": MagicMock(),
        "quickstart_docker.task": task,
    }
    spec = importlib.util.spec_from_file_location("test_evaluation_grid_module", GRID_FILE)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, timing_logger


def message(node, message_type="evaluate"):
    return types.SimpleNamespace(metadata=types.SimpleNamespace(
        dst_node_id=node, message_type=message_type,
    ), content={"config": {"server-round": 3}})


class EvaluationBatchTests(unittest.TestCase):
    def setUp(self):
        self.module, self.timing_logger = load_grid_with_stubs()
        self.grid = MagicMock()
        self.grid.send_and_receive.side_effect = lambda messages, **kwargs: list(messages)

    def test_logs_roundtrip_phase_and_client_ids(self):
        messages = [message(7, "train"), message(9, "train")]
        replies = self.module.EvaluationBatchGrid(self.grid, 0.2).send_and_receive(messages)

        self.assertEqual(replies, messages)
        call = self.timing_logger.call_args
        self.assertEqual(call.args[:2], ("server", "train_roundtrip"))
        self.assertEqual(call.kwargs["round"], 3)
        self.assertEqual(call.kwargs["requested"], 2)
        self.assertEqual(call.kwargs["received"], 2)
        self.assertEqual(call.kwargs["client_ids"], "7,9")
        self.assertEqual(call.kwargs["outcome"], "completed")

    def test_evaluates_every_client_once_in_bounded_sequential_batches(self):
        for count, fraction, expected in ((90, 0.1, 9), (90, 0.2, 18),
                                          (50, 0.2, 10), (20, 0.2, 4), (7, 0.2, 1)):
            with self.subTest(count=count, fraction=fraction):
                self.grid.reset_mock()
                messages = [message(node) for node in range(count)]
                replies = self.module.EvaluationBatchGrid(self.grid, fraction).send_and_receive(messages)
                self.assertEqual(replies, messages)
                batches = [call.args[0] for call in self.grid.send_and_receive.call_args_list]
                self.assertTrue(all(0 < len(batch) <= expected for batch in batches))
                self.assertEqual([msg.metadata.dst_node_id for batch in batches for msg in batch],
                                 list(range(count)))

    def test_training_is_not_batched_and_error_replies_are_preserved(self):
        wrapper = self.module.EvaluationBatchGrid(self.grid, 0.2)
        messages = [message(node, "train") for node in range(5)]
        wrapper.send_and_receive(messages, timeout=100)
        self.grid.send_and_receive.assert_called_once_with(messages, timeout=100)
        self.grid.reset_mock()
        failed_reply = object()
        self.grid.send_and_receive.side_effect = [[failed_reply], [object()]]
        replies = wrapper.send_and_receive([message(1), message(2)])
        self.assertIs(replies[0], failed_reply)
        self.assertEqual(len(replies), 2)

    def test_missing_replies_stop_later_batches(self):
        self.grid.send_and_receive.return_value = []
        self.grid.send_and_receive.side_effect = None
        wrapper = self.module.EvaluationBatchGrid(self.grid, 0.2)
        with self.assertRaisesRegex(TimeoutError, "remaining batches were not sent"):
            wrapper.send_and_receive([message(node) for node in range(10)], timeout=10)
        self.assertEqual(self.grid.send_and_receive.call_count, 1)

    def test_batches_share_one_timeout_budget(self):
        wrapper = self.module.EvaluationBatchGrid(self.grid, 0.5)
        with patch.object(self.module.time, "monotonic", side_effect=[100, 101, 105]):
            wrapper.send_and_receive([message(node) for node in range(4)], timeout=10)
        timeouts = [call.kwargs["timeout"] for call in self.grid.send_and_receive.call_args_list]
        self.assertEqual(timeouts, [9, 5])

    def test_invalid_fractions_are_rejected(self):
        for fraction in (0, -0.1, 1.1, math.nan, math.inf):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                self.module.EvaluationBatchGrid(self.grid, fraction)


@unittest.skipUnless(importlib.util.find_spec("flwr"), "Flower is not installed")
class FlowerIntegrationTests(unittest.TestCase):
    def test_actual_fedavg_aggregates_all_batch_replies_once(self):
        import numpy as np
        from flwr.app import Array, ArrayRecord, Message, MetricRecord, RecordDict
        from flwr.serverapp.strategy import FedAvg
        from flwr.supercore.task_identity import TaskIdentity

        spec = importlib.util.spec_from_file_location("real_evaluation_grid", GRID_FILE)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": MagicMock(), "quickstart_docker": MagicMock(),
                                     "quickstart_docker.task": MagicMock()}):
            spec.loader.exec_module(module)
        grid = MagicMock()
        grid.get_node_ids.return_value = list(range(1, 6))
        batches = []

        def send(messages, *, timeout=None):
            messages = list(messages)
            batches.append([(msg.metadata.message_type, msg.metadata.dst_node_id) for msg in messages])
            replies = []
            for msg in messages:
                node = msg.metadata.dst_node_id
                metrics = MetricRecord({"num-examples": node, "eval_acc": float(node)})
                content = {"metrics": metrics}
                if msg.metadata.message_type == "train":
                    content["arrays"] = msg.content["arrays"]
                replies.append(Message(RecordDict(content), reply_to=msg))
            return replies

        grid.send_and_receive.side_effect = send
        strategy = FedAvg(fraction_train=1.0, min_train_nodes=1,
                          min_evaluate_nodes=5, min_available_nodes=5)
        with patch.object(TaskIdentity, "_run_id", 1), patch.object(TaskIdentity, "_node_id", 1), \
             patch.object(TaskIdentity, "_task_id", 1):
            result = strategy.start(
                grid=module.EvaluationBatchGrid(grid, 0.4),
                initial_arrays=ArrayRecord({"w": Array(np.array([1.0]))}),
                num_rounds=1,
            )
        self.assertEqual([len(batch) for batch in batches], [5, 2, 2, 1])
        self.assertEqual({node for batch in batches[1:] for _, node in batch}, set(range(1, 6)))
        self.assertAlmostEqual(result.evaluate_metrics_clientapp[1]["eval_acc"], 55 / 15)


if __name__ == "__main__":
    unittest.main()
