import importlib.util
import sys
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch


APP_DIR = (Path(__file__).resolve().parents[1] / "benchmarks/baselines/"
           "quickstart-docker/quickstart_docker")


def load_module(name, modules):
    spec = importlib.util.spec_from_file_location(f"test_quickstart_{name}", APP_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class BatchSizeTests(unittest.TestCase):
    def test_timing_log_is_parseable_and_uses_nanoseconds(self):
        torch = MagicMock()
        nn = MagicMock()
        nn.Module = object
        torch.nn = nn
        modules = {name: MagicMock() for name in (
            "numpy", "torch.nn.functional", "torch.utils", "torch.utils.data",
            "torchvision", "torchvision.transforms", "flwr_datasets",
            "flwr_datasets.partitioner", "datasets", "PIL",
        )}
        modules.update({"torch": torch, "torch.nn": nn})
        timing = load_module("task", modules)
        output = StringIO()
        with patch.object(timing.time, "monotonic_ns", return_value=200), \
             redirect_stdout(output):
            timing.log_timing(
                "server", "train_roundtrip", 100, round=3, outcome="completed",
            )
        self.assertEqual(
            output.getvalue(),
            "[M4ML_TIMING] component=server operation=train_roundtrip "
            "duration_ns=100 round=3 outcome=completed\n",
        )

    def test_data_loaders_use_requested_batch_size(self):
        torch = MagicMock()
        nn = MagicMock()
        nn.Module = object
        torch.nn = nn
        modules = {name: MagicMock() for name in (
            "numpy", "torch.nn.functional", "torch.utils", "torch.utils.data",
            "torchvision", "torchvision.transforms", "flwr_datasets",
            "flwr_datasets.partitioner", "datasets", "PIL",
        )}
        modules.update({"torch": torch, "torch.nn": nn})
        task = load_module("task", modules)

        with patch.object(task.Path, "glob", return_value=[]):
            task.load_train_data(8)
            task.load_eval_data(8)
        self.assertEqual(task.DataLoader.call_args_list[0].kwargs,
                         {"batch_size": 8, "shuffle": True})
        self.assertEqual(task.DataLoader.call_args_list[1].kwargs,
                         {"batch_size": 8, "shuffle": False})

    def test_client_train_and_evaluation_use_run_config(self):
        client_api = MagicMock()
        client_app = client_api.ClientApp.return_value
        client_app.train.return_value = lambda function: function
        client_app.evaluate.return_value = lambda function: function
        task = MagicMock()
        timing_logger = MagicMock()
        task.log_timing = timing_logger
        task.test.return_value = (0.5, 0.75)
        modules = {
            "torch": MagicMock(), "flwr": MagicMock(), "flwr.app": MagicMock(),
            "flwr.clientapp": client_api, "quickstart_docker": MagicMock(),
            "quickstart_docker.task": task,
        }
        client = load_module("client_app", modules)
        context = types.SimpleNamespace(run_config={"batch_size": 8, "local_epochs": 1, "seed": 42})
        message = MagicMock()
        message.content = {
            "arrays": MagicMock(),
            "config": {"lr": 0.01, "proximal_mu": 0.0, "server-round": 3},
        }
        task.train.return_value = 1.0

        client.train(message, context)
        client.evaluate(message, context)

        task.load_train_data.assert_called_once_with(8)
        task.load_eval_data.assert_called_once_with(8)
        self.assertEqual(task.seed_client.call_args_list, [unittest.mock.call(42, 3)] * 2)
        timing_calls = {
            (call.args[1], call.kwargs["round"])
            for call in timing_logger.call_args_list
        }
        self.assertTrue({
            ("local_fit", 3),
            ("train_task", 3),
            ("local_evaluate", 3),
            ("evaluate_task", 3),
        } <= timing_calls)

    def test_client_seed_is_stable_per_partition_and_round(self):
        torch = MagicMock()
        nn = MagicMock()
        nn.Module = object
        torch.nn = nn
        modules = {name: MagicMock() for name in (
            "numpy", "torch.nn.functional", "torch.utils", "torch.utils.data",
            "torchvision", "torchvision.transforms", "flwr_datasets",
            "flwr_datasets.partitioner", "datasets", "PIL",
        )}
        modules.update({"torch": torch, "torch.nn": nn})
        task = load_module("task", modules)

        with patch.object(task.Path, "read_text", return_value='{"_fingerprint":"client-a"}'), \
             patch.object(task, "seed_randomness") as seed:
            task.seed_client(42, 1)
            task.seed_client(42, 1)
            task.seed_client(42, 2)
            self.assertEqual(seed.call_args_list[0], seed.call_args_list[1])
            self.assertNotEqual(seed.call_args_list[0], seed.call_args_list[2])
            first = seed.call_args_list[0]
        with patch.object(task.Path, "read_text", return_value='{"_fingerprint":"client-b"}'), \
             patch.object(task, "seed_randomness") as seed:
            task.seed_client(42, 1)
            self.assertNotEqual(first, seed.call_args)
        with self.assertRaises(ValueError):
            task.seed_client(-1, 1)
        with self.assertRaises(ValueError):
            task.seed_client(42, 0)


if __name__ == "__main__":
    unittest.main()
