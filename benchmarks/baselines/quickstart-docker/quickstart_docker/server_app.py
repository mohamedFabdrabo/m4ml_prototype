"""quickstart-docker: A Flower / PyTorch app."""

import os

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
    print(f"[M4ML] Algorithm: {algorithm}; proximal_mu={proximal_mu}")

    # Load global model
    num_classes = int(os.environ.get("M4ML_NUM_CLASSES", "10"))
    input_channels = int(os.environ.get("M4ML_INPUT_CHANNELS", "3"))
    if num_classes < 1 or input_channels not in {1, 3}:
        raise ValueError("Model requires positive classes and 1 or 3 input channels")
    global_model = Net(num_classes=num_classes, in_channels=input_channels)
    arrays = ArrayRecord(global_model.state_dict())

    # Initialize FedAvg strategy
    strategy = FedAvg(fraction_train=fraction_train, min_train_nodes=1)

    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        num_rounds=num_rounds,
        train_config=ConfigRecord({"lr": lr, "proximal_mu": proximal_mu}),
        evaluate_fn=evaluate
    )

    # Save final model to disk
    print("\nSaving final model to disk...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, "final_model.pt")

def evaluate(server_round:int,arrays: ArrayRecord) -> MetricRecord:
    state_dict = arrays.to_torch_state_dict()
    model = Net(
        num_classes=state_dict["fc2.weight"].shape[0],
        in_channels=state_dict["conv1.weight"].shape[1],
    )
    model.load_state_dict(state_dict)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    valloader = load_eval_data()

    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        valloader,
        device,
    )

    # Construct and return reply Message
    return MetricRecord( {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc
    })
