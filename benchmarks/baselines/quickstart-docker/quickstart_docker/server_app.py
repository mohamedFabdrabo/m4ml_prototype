"""quickstart-docker: A Flower / PyTorch app."""

import os
import sys
import time
import traceback
from functools import partial

import torch
from flwr.app import ArrayRecord, ConfigRecord,Context, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from quickstart_docker.task import test as test_fn
from quickstart_docker.task import Net, load_data, load_train_data, load_eval_data


from quickstart_docker.task import Net

# Create ServerApp
app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    fraction_train: float = context.run_config["fraction_train"]
    num_rounds: int = context.run_config["num_server_rounds"]
    lr: float = context.run_config["learning_rate"]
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
        f"fraction_train={fraction_train}, proximal_mu={proximal_mu}",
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
    strategy = FedAvg(fraction_train=fraction_train, **strategy_options)

    # Start strategy, run FedAvg for `num_rounds`
    run_started = time.monotonic()
    try:
        result = strategy.start(
            grid=grid,
            initial_arrays=arrays,
            num_rounds=num_rounds,
            train_config=ConfigRecord({"lr": lr, "proximal_mu": proximal_mu}),
            evaluate_fn=partial(evaluate, batch_size=context.run_config["batch_size"])
        )
    except Exception as exc:
        print(f"[M4ML] ServerApp failed during strategy.start: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise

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
        return MetricRecord({
            "eval_loss": eval_loss,
            "eval_acc": eval_acc
        })
    except Exception as exc:
        print(f"[M4ML] Global evaluation failed: round={server_round}, error={exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise
