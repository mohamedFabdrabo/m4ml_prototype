import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
HAS_DEPS = all(importlib.util.find_spec(name) for name in ("numpy", "flwr", "rdflib"))
if HAS_DEPS:
    sys.path.insert(0, str(ROOT / "benchmarks/baselines/m4ml_selection"))
    import numpy as np
    from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
    from flwr.supercore.task_identity import TaskIdentity

    from rdflib import Literal
    from quickstart_docker.selection_data import split_indices
    from quickstart_docker.selection_graph import EX, build_graph, select_clients
    from quickstart_docker.selection_strategy import RDFSelectionFedAvg
    sys.path.pop(0)


QUERY = ROOT / "deploy/resources/cifar100/selection_query.rq"


def partitions():
    return [
        (f"partition-{i}", [4 if i < 2 else 1] * 100)
        for i in range(10)
    ]


@unittest.skipUnless(HAS_DEPS, "Flower, NumPy and RDFLib are required")
class SelectionTests(unittest.TestCase):
    def test_stratified_split_is_disjoint_reproducible_and_keeps_singletons(self):
        labels = [0] * 20 + [1] * 9 + [2]
        train, validation = split_indices(labels, "fingerprint")
        self.assertEqual((train, validation), split_indices(labels, "fingerprint"))
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train) | set(validation), set(range(len(labels))))
        self.assertIn(29, train)
        self.assertEqual([labels[index] for index in validation].count(0), 2)
        self.assertEqual([labels[index] for index in validation].count(1), 1)

    def test_initial_cohort_minimizes_distribution_distance(self):
        counts = [[13, 16, 17, 3], [5, 12, 7, 9], [0, 7, 3, 18], [0, 3, 5, 16]]
        data = [(str(i), [label for label, count in enumerate(row) for _ in range(count)])
                for i, row in enumerate(counts)]
        graph = build_graph(data)
        self.assertEqual(select_clients(graph, QUERY, ["0", "1", "2", "3"], 2, server_round=1),
                         ["0", "2"])

    def test_sparql_uses_class_errors_and_soft_participation_penalty(self):
        data = [("a", [0] * 100), ("b", [0] * 100),
                ("c", [1] * 100), ("d", [1] * 100)]
        graph = build_graph(data)
        fingerprints = [key for key, _ in data]
        selected = select_clients(graph, QUERY, fingerprints, 1, server_round=2, errors={0: 1.0, 1: 0.0})
        self.assertEqual(selected, ["a"])
        self.assertEqual(select_clients(graph, QUERY, fingerprints, 1, server_round=2,
                                        errors={0: 0.0, 1: 1.0}), ["c"])
        for fingerprint in ("a", "b"):
            graph.set((EX[f"client/{fingerprint}"], EX.participations, Literal(1)))
        self.assertEqual(select_clients(graph, QUERY, fingerprints, 1, server_round=2,
                                        errors={0: 0.0, 1: 0.0}), ["c"])
        with self.assertRaisesRegex(ValueError, "cover all"):
            select_clients(graph, QUERY, fingerprints, 1, server_round=2, errors={0: 1.0})
        with self.assertRaisesRegex(ValueError, "Invalid validation error"):
            select_clients(graph, QUERY, fingerprints, 1, server_round=2,
                           errors={0: float("nan"), 1: 0.0})

    def test_unknown_clients_and_duplicate_fingerprints_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_graph([("same", [0]), ("same", [1])])
        graph = build_graph(partitions())
        with self.assertRaisesRegex(ValueError, "do not match"):
            select_clients(graph, QUERY, ["unknown"], 1, server_round=1)

    def test_sparql_timing_reports_round_and_query_count(self):
        output = io.StringIO()
        with redirect_stdout(output):
            selected = select_clients(
                build_graph(partitions()), QUERY, [key for key, _ in partitions()],
                6, server_round=3, errors={1: 1.0, 4: 1.0},
            )
        self.assertEqual(len(selected), 6)
        self.assertRegex(
            output.getvalue(),
            r"operation=sparql_select round=3 duration_s=\d+\.\d+ queries=6",
        )

    def test_two_flower_rounds_use_validation_and_select_seven(self):
        graph = build_graph(partitions())
        strategy = RDFSelectionFedAvg(
            graph=graph, query_path=QUERY, fraction_train=0.7,
            min_train_nodes=7, min_evaluate_nodes=10, min_available_nodes=10,
        )
        grid = MagicMock()
        grid.get_node_ids.return_value = list(range(1, 11))
        selection = []

        def send(messages, *, timeout=None):
            messages = list(messages)
            if not messages:
                return []
            if messages[0].metadata.message_type == "query.identify":
                return [
                    Message(RecordDict({"identity": ConfigRecord(
                        {"fingerprint": f"partition-{msg.metadata.dst_node_id - 1}"}
                    )}), reply_to=msg)
                    for msg in messages
                ]
            if messages[0].metadata.message_type == "train":
                selection.append([msg.metadata.dst_node_id for msg in messages])
            return [
                Message(RecordDict({
                    **({"arrays": msg.content["arrays"]}
                       if msg.metadata.message_type == "train" else {}),
                    "metrics": MetricRecord({"num-examples": 1, "train_loss": 1.0}
                                            if msg.metadata.message_type == "train"
                                            else {"num-examples": 1, "eval_acc": 0.5}),
                }), reply_to=msg)
                for msg in messages
            ]

        def evaluate(round_number, arrays):
            strategy.validation_errors = {1: float(round_number > 0), 4: float(round_number == 0)}
            return MetricRecord({"eval_acc": 0.5})

        grid.send_and_receive.side_effect = send
        arrays = ArrayRecord({"weight": Array(np.array([1.0]))})
        with patch.object(TaskIdentity, "_run_id", 1), patch.object(TaskIdentity, "_node_id", 1), \
             patch.object(TaskIdentity, "_task_id", 1), \
             patch("quickstart_docker.selection_strategy.select_clients", wraps=select_clients) as matching:
            strategy.start(grid=grid, initial_arrays=arrays, num_rounds=2, evaluate_fn=evaluate)
        self.assertEqual(matching.call_args_list[0].kwargs["errors"], {1: 0.0, 4: 1.0})
        self.assertEqual(matching.call_args_list[1].kwargs["errors"], {1: 1.0, 4: 0.0})
        self.assertEqual([len(nodes) for nodes in selection], [7, 7])
        self.assertTrue(all(len(set(nodes)) == 7 for nodes in selection))
        counts = [int(graph.value(EX[f"client/partition-{i}"], EX.participations)) for i in range(10)]
        self.assertEqual(sum(counts), 14)
        self.assertNotEqual(set(selection[0]), set(selection[1]))

    def test_aggregate_requires_seven_successful_replies(self):
        strategy = RDFSelectionFedAvg(
            graph=build_graph(partitions()), query_path=QUERY, min_available_nodes=10,
        )
        successful = MagicMock()
        successful.has_error.return_value = False
        failed = MagicMock()
        failed.has_error.return_value = True
        for replies in ([successful] * 6, [successful] * 8, [successful] * 6 + [failed]):
            with self.subTest(count=len(replies), has_failure=failed in replies), \
                 self.assertRaisesRegex(RuntimeError, "7 successful training replies"):
                strategy.aggregate_train(1, replies)

    def test_failed_aggregation_does_not_update_participation(self):
        from flwr.serverapp.strategy import FedAvg

        graph = build_graph(partitions())
        strategy = RDFSelectionFedAvg(
            graph=graph, query_path=QUERY, min_available_nodes=10,
        )
        strategy.selected = [f"partition-{i}" for i in range(7)]
        successful = MagicMock()
        successful.has_error.return_value = False
        with patch.object(FedAvg, "aggregate_train", side_effect=RuntimeError("aggregation failed")), \
                 self.assertRaisesRegex(RuntimeError, "aggregation failed"):
            strategy.aggregate_train(1, [successful] * 7)
        self.assertEqual(
            [int(graph.value(EX[f"client/partition-{i}"], EX.participations)) for i in range(10)],
            [0] * 10,
        )

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "flwr_datasets")),
        "Server runtime dependencies are required",
    )
    def test_server_accepts_seventy_percent_rdf_configuration(self):
        from quickstart_docker import server_app

        config = {
            "fraction_train": 0.7, "num_server_rounds": 50, "learning_rate": 0.01,
            "seed": 42, "evaluation_batch_fraction": 0.5, "batch_size": 16,
        }
        with tempfile.TemporaryDirectory() as output, \
             patch.dict(os.environ, {
                 "M4ML_MIN_AVAILABLE_NODES": "10", "M4ML_SELECTION_MODE": "rdf",
                 "M4ML_LOG_DIR": output, "M4ML_ALGORITHM": "FedAvg",
             }), \
             patch.object(server_app, "seed_randomness"), \
             patch.object(server_app, "Net") as model, \
             patch.object(server_app, "load_selection_data", return_value=([], [])), \
             patch.object(server_app, "build_graph", return_value=MagicMock()), \
             patch.object(server_app, "RDFSelectionFedAvg", side_effect=RuntimeError("constructed")) as strategy:
            model.return_value.state_dict.return_value = {}
            with self.assertRaisesRegex(RuntimeError, "constructed"):
                server_app.main(MagicMock(), types.SimpleNamespace(run_config=config))
        self.assertEqual(strategy.call_args.kwargs["fraction_train"], 0.7)
        self.assertEqual(strategy.call_args.kwargs["min_train_nodes"], 7)
        self.assertEqual(strategy.call_args.kwargs["min_available_nodes"], 10)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "flwr_datasets")),
        "Server runtime dependencies are required",
    )
    def test_server_random_mode_uses_flower_fedavg(self):
        from quickstart_docker import server_app

        config = {
            "fraction_train": 0.7, "num_server_rounds": 50, "learning_rate": 0.001,
            "seed": 42, "evaluation_batch_fraction": 0.5, "batch_size": 16,
        }
        with tempfile.TemporaryDirectory() as output, \
             patch.dict(os.environ, {
                 "M4ML_MIN_AVAILABLE_NODES": "10", "M4ML_SELECTION_MODE": "random",
                 "M4ML_LOG_DIR": output, "M4ML_ALGORITHM": "FedAvg",
             }), \
             patch.object(server_app, "seed_randomness"), \
             patch.object(server_app, "Net") as model, \
             patch.object(server_app, "load_selection_data", return_value=([], [])), \
             patch.object(server_app, "build_graph", return_value=MagicMock()), \
             patch.object(server_app, "RDFSelectionFedAvg") as rdf_strategy, \
             patch.object(server_app, "FedAvg") as fedavg, \
             redirect_stdout(io.StringIO()):
            model.return_value.state_dict.return_value = {}
            fedavg.return_value.start.side_effect = RuntimeError("strategy started")
            with self.assertRaisesRegex(RuntimeError, "strategy started"):
                server_app.main(MagicMock(), types.SimpleNamespace(run_config=config))
        rdf_strategy.assert_not_called()
        self.assertEqual(fedavg.call_args.kwargs["fraction_train"], 0.7)
        self.assertEqual(fedavg.call_args.kwargs["min_train_nodes"], 7)
        self.assertEqual(fedavg.call_args.kwargs["min_available_nodes"], 10)

    def test_missing_identity_reply_fails_instead_of_sampling_randomly(self):
        strategy = RDFSelectionFedAvg(
            graph=build_graph(partitions()), query_path=QUERY,
            min_available_nodes=10,
        )
        grid = MagicMock()
        grid.get_node_ids.return_value = list(range(1, 11))
        grid.send_and_receive.return_value = []
        with patch.object(TaskIdentity, "_run_id", 1), patch.object(TaskIdentity, "_node_id", 1), \
             patch.object(TaskIdentity, "_task_id", 1), \
             self.assertRaisesRegex(RuntimeError, "0/10 client identities"):
            strategy.configure_train(1, ArrayRecord(), ConfigRecord(), grid)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "flwr_datasets")),
        "Client runtime dependencies are required",
    )
    def test_client_dispatches_identity_query(self):
        from flwr.app import Context
        from quickstart_docker import client_app

        context = Context(run_id=1, node_id=5, node_config={}, state=RecordDict(), run_config={})
        with patch.object(TaskIdentity, "_run_id", 1), patch.object(TaskIdentity, "_node_id", 1), \
             patch.object(TaskIdentity, "_task_id", 1), \
             patch.object(client_app, "partition_fingerprint", return_value="partition-4"):
            message = Message(
                RecordDict({"config": ConfigRecord()}),
                message_type="query.identify", dst_node_id=5,
            )
            reply = client_app.app(message, context)
        self.assertEqual(reply.content["identity"]["fingerprint"], "partition-4")

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "flwr_datasets")),
        "Server runtime dependencies are required",
    )
    def test_validation_accuracy_is_independent_of_test_accuracy(self):
        import torch
        from quickstart_docker import server_app

        labels = torch.arange(100)
        predictions = labels.clone()
        predictions[0] = 1

        class FakeModel:
            def __init__(self, **kwargs):
                pass

            def load_state_dict(self, state_dict):
                pass

            def to(self, device):
                pass

            def eval(self):
                pass

            def __call__(self, images):
                outputs = torch.zeros((len(labels), 100))
                outputs[torch.arange(len(labels)), predictions] = 1
                return outputs

        arrays = ArrayRecord({
            "fc2.weight": Array(np.zeros((100, 1), dtype=np.float32)),
            "conv1.weight": Array(np.zeros((1, 3, 1, 1), dtype=np.float32)),
        })
        validation = [{"data": torch.zeros((len(labels), 3, 2, 2)), "label": labels}]
        strategy = RDFSelectionFedAvg(
            graph=build_graph(partitions()), query_path=QUERY, min_available_nodes=10,
        )
        test_loader = MagicMock()
        test_loader.dataset = [0]
        with patch.object(server_app, "Net", FakeModel), \
             patch.object(server_app.torch.cuda, "is_available", return_value=False), \
             patch.object(server_app, "load_eval_data", return_value=test_loader), \
             patch.object(server_app, "test_fn", return_value=(0.2, 0.1)):
            metrics = server_app.evaluate(0, arrays, 8, validation, strategy)
        self.assertAlmostEqual(metrics["validation_acc"], 99 / 100)
        self.assertEqual(metrics["eval_acc"], 0.1)
        self.assertEqual(strategy.validation_errors[0], 1.0)
        self.assertEqual(strategy.validation_errors[1], 0.0)


if __name__ == "__main__":
    unittest.main()
