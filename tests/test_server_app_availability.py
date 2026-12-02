import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


SERVER_APP = (Path(__file__).resolve().parents[1] / "benchmarks/baselines/"
              "quickstart-docker/quickstart_docker/server_app.py")


def load_server_app():
    app_api = MagicMock()
    server_api = MagicMock()
    server_api.Grid = type("Grid", (), {})
    server_api.ServerApp.return_value.main.return_value = lambda function: function
    class FedAvgStub:
        constructor = MagicMock()

        def __init__(self, *args, **kwargs):
            FedAvgStub.constructor(*args, **kwargs)
            self.start = FedAvgStub.constructor.return_value.start

        def configure_train(self, server_round, arrays, config, grid):
            return []

        def aggregate_train(self, server_round, replies):
            return None, None

    strategy_api = types.ModuleType("flwr.serverapp.strategy")
    strategy_api.FedAvg = FedAvgStub
    task_api = MagicMock()
    task_api.log_timing = MagicMock()
    modules = {
        "torch": MagicMock(),
        "flwr": MagicMock(),
        "flwr.app": app_api,
        "flwr.serverapp": server_api,
        "flwr.serverapp.strategy": strategy_api,
        "quickstart_docker": MagicMock(),
        "quickstart_docker.task": task_api,
        "flwr.supercore": MagicMock(),
        "flwr.supercore.run": MagicMock(),
    }
    spec = importlib.util.spec_from_file_location("test_server_app", SERVER_APP)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, FedAvgStub.constructor


class ServerAppAvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.module, self.fedavg = load_server_app()
        self.context = types.SimpleNamespace(run_config={
            "fraction_train": 0.8, "num_server_rounds": 2, "learning_rate": 0.01,
            "batch_size": 8, "evaluation_batch_fraction": 0.2, "seed": 42,
        })

    def test_explicit_minimum_waits_and_keeps_sampling_fraction(self):
        with patch.dict("os.environ", {"M4ML_MIN_AVAILABLE_NODES": "50"}, clear=True):
            self.module.main(MagicMock(), self.context)
        self.fedavg.assert_called_once_with(
            fraction_train=0.8, min_train_nodes=40,
            min_evaluate_nodes=50, min_available_nodes=50,
        )

    def test_unset_minimum_preserves_existing_strategy_defaults(self):
        with patch.dict("os.environ", {}, clear=True):
            self.module.main(MagicMock(), self.context)
        self.fedavg.assert_called_once_with(fraction_train=0.8, min_train_nodes=1)

    def test_invalid_minimum_is_rejected(self):
        for value in ("0", "-1", "invalid", ""):
            with self.subTest(value=value), patch.dict(
                "os.environ", {"M4ML_MIN_AVAILABLE_NODES": value}, clear=True
            ):
                with self.assertRaises(ValueError):
                    self.module.main(MagicMock(), self.context)
                self.fedavg.assert_not_called()

    def test_global_evaluation_uses_configured_batch_size(self):
        self.module.test_fn.return_value = (0.5, 0.75)
        with patch.dict("os.environ", {}, clear=True):
            self.module.main(MagicMock(), self.context)
        callback = self.fedavg.return_value.start.call_args.kwargs["evaluate_fn"]
        callback(1, MagicMock())
        self.module.load_eval_data.assert_called_once_with(8)

    def test_strategy_uses_configured_evaluation_batch_grid(self):
        grid = MagicMock()
        with patch.dict("os.environ", {}, clear=True), \
             patch.object(self.module, "EvaluationBatchGrid") as batch_grid:
            self.module.main(grid, self.context)
        batch_grid.assert_called_once_with(grid, 0.2)
        self.assertIs(self.fedavg.return_value.start.call_args.kwargs["grid"], batch_grid.return_value)

    def test_strategy_logs_train_configuration_and_aggregation(self):
        timing_logger = self.module.log_timing
        timing_logger.reset_mock()
        strategy = self.module.TimingFedAvg()
        strategy.configure_train(2, MagicMock(), MagicMock(), MagicMock())
        strategy.aggregate_train(2, [MagicMock()])

        operations = [
            (call.args[1], call.kwargs["round"], call.kwargs["outcome"])
            for call in timing_logger.call_args_list
        ]
        self.assertEqual(operations, [
            ("configure_train", 2, "completed"),
            ("aggregate_train", 2, "completed"),
        ])

    def test_seed_is_applied_before_model_creation(self):
        order = MagicMock()
        order.attach_mock(self.module.seed_randomness, "seed")
        order.attach_mock(self.module.Net, "model")
        with patch.dict("os.environ", {}, clear=True):
            self.module.main(MagicMock(), self.context)
        self.assertEqual(order.mock_calls[0].args, (42,))
        self.assertEqual(order.mock_calls[0][0], "seed")
        self.assertEqual(order.mock_calls[1][0], "model")


if __name__ == "__main__":
    unittest.main()
