"""quickstart-docker: A Flower / PyTorch app."""

import os
import sys
import time
import traceback
from collections.abc import Iterable
from functools import partial

import torch
from flwr.app import ArrayRecord, ConfigRecord,Context, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.supercore.run import Run
from quickstart_docker.task import (
    Net, load_data, load_train_data, load_eval_data, log_timing, seed_randomness,
)


from quickstart_docker.task import Net
from quickstart_docker.task import test as test_fn

# Create ServerApp
app = ServerApp()


class EvaluationBatchGrid(Grid):
    """Delegate Grid operations, sending evaluation messages in sequential batches."""

    def __init__(self, grid: Grid, fraction: float) -> None:
        if not 0 < fraction <= 1:
            raise ValueError("evaluation_batch_fraction must be greater than 0 and at most 1")
        self._grid = grid
        self._fraction = fraction

    def set_run(self, run: Run) -> None:
        self._grid.set_run(run)

    @property
    def run(self) -> Run:
        return self._grid.run

    def create_message(
        self, content: RecordDict, message_type: str, dst_node_id: int,
        group_id: str, ttl: float | None = None,
    ) -> Message:
        return self._grid.create_message(content, message_type, dst_node_id, group_id, ttl)

    def get_node_ids(self) -> Iterable[int]:
        return self._grid.get_node_ids()

    def get_nodes(self):
        return self._grid.get_nodes()

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        return self._grid.push_messages(messages)

    def pull_messages(self, message_ids: Iterable[str]) -> Iterable[Message]:
        return self._grid.pull_messages(message_ids)

    def send_and_receive(
        self, messages: Iterable[Message], *, timeout: float | None = None,
    ) -> Iterable[Message]:
        messages = list(messages)
        if not messages:
            return self._grid.send_and_receive(messages, timeout=timeout)
        evaluation = [message.metadata.message_type == MessageType.EVALUATE for message in messages]
        phase = "evaluate" if all(evaluation) else "train" if not any(evaluation) else "mixed"
        try:
            server_round = messages[0].content["config"]["server-round"]
        except (AttributeError, KeyError, TypeError):
            server_round = "unknown"
        client_ids = ",".join(str(message.metadata.dst_node_id) for message in messages)
        started_ns = time.monotonic_ns()
        replies = None
        outcome = "error"
        try:
            replies = self._send_and_receive(messages, timeout, evaluation)
            outcome = "completed"
            return replies
        finally:
            log_timing(
                "server",
                f"{phase}_roundtrip",
                started_ns,
                round=server_round,
                requested=len(messages),
                received=len(replies) if replies is not None else 0,
                client_ids=client_ids,
                outcome=outcome,
            )

    def _send_and_receive(
        self, messages: list[Message], timeout: float | None, evaluation: list[bool],
    ) -> list[Message]:
        if not any(evaluation):
            return list(self._grid.send_and_receive(messages, timeout=timeout))
        if not all(evaluation):
            raise ValueError("Cannot batch mixed evaluation and non-evaluation messages")

        batch_size = max(1, int(len(messages) * self._fraction))
        total_batches = (len(messages) + batch_size - 1) // batch_size
        deadline = None if timeout is None else time.monotonic() + timeout
        replies = []
        for offset in range(0, len(messages), batch_size):
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Client evaluation timed out before all batches were sent")
            batch = messages[offset:offset + batch_size]
            print(
                f"[M4ML] Client evaluation batch {offset // batch_size + 1}/{total_batches}: "
                f"{len(batch)} clients",
                flush=True,
            )
            batch_replies = list(self._grid.send_and_receive(batch, timeout=remaining))
            if len(batch_replies) != len(batch):
                raise TimeoutError(
                    f"Client evaluation batch returned {len(batch_replies)}/{len(batch)} replies; "
                    "remaining batches were not sent"
                )
            replies.extend(batch_replies)
        return replies


class TimingFedAvg(FedAvg):
    """FedAvg with per-round configuration and aggregation timings."""

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        started_ns = time.monotonic_ns()
        outcome = "error"
        try:
            messages = super().configure_train(server_round, arrays, config, grid)
            outcome = "completed"
            return messages
        finally:
            log_timing(
                "server",
                "configure_train",
                started_ns,
                round=server_round,
                outcome=outcome,
            )

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies = list(replies)
        started_ns = time.monotonic_ns()
        outcome = "error"
        try:
            result = super().aggregate_train(server_round, replies)
            outcome = "completed"
            return result
        finally:
            log_timing(
                "server",
                "aggregate_train",
                started_ns,
                round=server_round,
                replies=len(replies),
                outcome=outcome,
            )


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    fraction_train: float = context.run_config["fraction_train"]
    num_rounds: int = context.run_config["num_server_rounds"]
    lr: float = context.run_config["learning_rate"]
    seed: int = context.run_config["seed"]
    seed_randomness(seed)
    evaluation_batch_fraction: float = context.run_config["evaluation_batch_fraction"]
    evaluation_grid = EvaluationBatchGrid(grid, evaluation_batch_fraction)
    algorithm = os.environ.get("M4ML_ALGORITHM", "FedAvg")
    proximal_mu = float(os.environ.get("M4ML_PROXIMAL_MU", "1.0"))
    if algorithm not in {"FedAvg", "FedProx"}:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    if algorithm == "FedProx" and proximal_mu <= 0:
        raise ValueError("FedProx requires M4ML_PROXIMAL_MU to be greater than zero")
    if algorithm == "FedAvg":
        proximal_mu = 0.0
    print(
        f"[M4ML] ServerApp starting: algorithm={algorithm}, rounds={num_rounds}, "
        f"fraction_train={fraction_train}, evaluation_batch_fraction={evaluation_batch_fraction}, "
        f"seed={seed}, proximal_mu={proximal_mu}",
        flush=True,
    )

    # Load global model
    num_classes = int(os.environ.get("M4ML_NUM_CLASSES", "10"))
    input_channels = int(os.environ.get("M4ML_INPUT_CHANNELS", "3"))
    if num_classes < 1 or input_channels not in {1, 3}:
        raise ValueError("Model requires positive classes and 1 or 3 input channels")
    global_model = Net(num_classes=num_classes, in_channels=input_channels)
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    strategy_options = {"min_train_nodes": 1}
    minimum = os.environ.get("M4ML_MIN_AVAILABLE_NODES")
    if minimum is not None:
        min_available_nodes = int(minimum)
        if min_available_nodes < 1:
            raise ValueError("M4ML_MIN_AVAILABLE_NODES must be positive")
        # Flower calculates sample sizes before waiting for available nodes.
        strategy_options.update(
            min_available_nodes=min_available_nodes,
            min_train_nodes=max(1, int(min_available_nodes * fraction_train)),
            min_evaluate_nodes=min_available_nodes,
        )
    strategy = TimingFedAvg(fraction_train=fraction_train, **strategy_options)

    # Start strategy, run FedAvg for `num_rounds`
    run_started = time.monotonic()
    run_started_ns = time.monotonic_ns()
    run_succeeded = False
    try:
        result = strategy.start(
            grid=evaluation_grid,
            initial_arrays=arrays,
            num_rounds=num_rounds,
            train_config=ConfigRecord({"lr": lr, "proximal_mu": proximal_mu}),
            evaluate_fn=partial(evaluate, batch_size=context.run_config["batch_size"])
        )
        run_succeeded = True
    except Exception as exc:
        print(f"[M4ML] ServerApp failed during strategy.start: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        log_timing(
            "server",
            "strategy_run",
            run_started_ns,
            rounds=num_rounds,
            outcome="completed" if run_succeeded else "error",
        )

    # Save final model to disk
    print(
        f"[M4ML] ServerApp strategy completed in {time.monotonic() - run_started:.1f}s; "
        "saving final model",
        flush=True,
    )
    state_dict = result.arrays.to_torch_state_dict()
    try:
        torch.save(state_dict, "final_model.pt")
    except Exception as exc:
        print(f"[M4ML] Failed to save final model: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise
    print("[M4ML] ServerApp run completed successfully", flush=True)

def evaluate(server_round:int,arrays: ArrayRecord, batch_size: int) -> MetricRecord:
    evaluation_started = time.monotonic()
    evaluation_started_ns = time.monotonic_ns()
    evaluation_succeeded = False
    print(f"[M4ML] Global evaluation started: round={server_round}", flush=True)
    try:
        state_dict = arrays.to_torch_state_dict()
        model = Net(
            num_classes=state_dict["fc2.weight"].shape[0],
            in_channels=state_dict["conv1.weight"].shape[1],
        )
        model.load_state_dict(state_dict)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model.to(device)

        valloader = load_eval_data(batch_size)
        eval_loss, eval_acc = test_fn(model, valloader, device)
        print(
            f"[M4ML] Global evaluation completed: round={server_round}, "
            f"examples={len(valloader.dataset)}, loss={eval_loss}, accuracy={eval_acc}, "
            f"elapsed={time.monotonic() - evaluation_started:.1f}s",
            flush=True,
        )
        metrics = MetricRecord({
            "eval_loss": eval_loss,
            "eval_acc": eval_acc
        })
        evaluation_succeeded = True
        return metrics
    except Exception as exc:
        print(f"[M4ML] Global evaluation failed: round={server_round}, error={exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        log_timing(
            "server",
            "global_evaluate",
            evaluation_started_ns,
            round=server_round,
            outcome="completed" if evaluation_succeeded else "error",
        )
