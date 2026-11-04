"""server_app.py: Unified server orchestration file supporting FedProx and FedBN baselines."""

import json
from collections.abc import Callable
import os
import torch
from torch.utils.data import DataLoader

from flwr.common import Context, Metrics, ndarrays_to_parameters
from flwr.common.typing import NDArrays, Scalar
from flwr.server import (
    ServerApp,
    ServerAppComponents,
    ServerConfig,
    SimpleClientManager,
)

from .dataset import prepare_test_loader
from .model import get_weights, instantiate_model, set_weights, test
from .server import ResultsSaverServer, history_saver
from .strategy import FedAvgWithStragglerDrop
from .utils import context_to_easydict

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"


def gen_evaluate_fn(
    testloader: DataLoader,
    device: torch.device,
    run_config: dict,
) -> Callable[[int, NDArrays, dict[str, Scalar]], tuple[float, dict[str, Scalar]] | None]:
    """Generate the function for centralized evaluation (Skipped during FedBN runs)."""

    def evaluate(
        server_round: int, parameters_ndarrays: NDArrays, config: dict[str, Scalar]
    ) -> tuple[float, dict[str, Scalar]] | None:
        net = instantiate_model(run_config)
        set_weights(net, parameters_ndarrays)
        net.to(device)

        loss, accuracy = test(net, testloader, device=device)
        return loss, {"accuracy": accuracy}

    return evaluate


def weighted_average(metrics: list[tuple[int, Metrics]]) -> Metrics:
    """Perform a weighted average aggregation across reporting client datasets with a safe KeyError fallback."""
    accuracies = []
    examples = []

    for num_examples, m in metrics:
        # Avoid crashing if a straggler client fails to compute an accuracy value
        if "accuracy" in m:
            accuracies.append(num_examples * float(m["accuracy"]))
            examples.append(num_examples)

    if not examples or sum(examples) == 0:
        return {"accuracy": 0.0}

    return {"accuracy": sum(accuracies) / sum(examples)}


def server_fn(context: Context):
    """Construct components that set the ServerApp behaviour."""
    print("### BEGIN: Experiment Config ###")
    configs = context_to_easydict(context)
    run_config = configs.run_config  # pylint: disable=E1101
    print(json.dumps(run_config, indent=4))
    print("### END: Experiment Config ###")

    algorithm_name = str(run_config.algorithm.name).lower()

    # 1. STRATEGY-SAFE WEIGHT INITIALIZATION
    raw_model = instantiate_model(run_config)
    if algorithm_name == "fedbn":
        # Extract only tracking weights, omitting local batch norm components
        ndarrays = [val.cpu().numpy() for name, val in raw_model.state_dict().items() if "bn" not in name]
    else:
        ndarrays = get_weights(raw_model)

    parameters = ndarrays_to_parameters(ndarrays)

    def get_on_fit_config():
        def fit_config_fn(server_round: int):
            return {"current_round": server_round}
        return fit_config_fn

    # 2. DYNAMIC EVALUATION CONTEXT ROUTING
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if algorithm_name == "fedbn":
        # Disable centralized evaluation for FedBN
        evaluate_fn = None
    else:
        # Enable full centralized evaluation for FedProx / FedAvg benchmarks
        testloader = prepare_test_loader(
            configs.run_config.dataset,       # pylint: disable=E1101
            configs.run_config.algorithm.name # pylint: disable=E1101
        )
        evaluate_fn = gen_evaluate_fn(
            testloader,
            device=device,
            run_config=configs.run_config,    # pylint: disable=E1101
        )

    # Define Strategy
    strategy = FedAvgWithStragglerDrop(
        fraction_fit=float(run_config.algorithm.fraction_fit),
        fraction_evaluate=run_config.algorithm.fraction_evaluate,
        min_available_clients=run_config.algorithm.min_available_clients,
        initial_parameters=parameters,
        on_fit_config_fn=get_on_fit_config(),
        evaluate_fn=evaluate_fn,
        evaluate_metrics_aggregation_fn=weighted_average,
        fit_metrics_aggregation_fn=weighted_average,
    )

    client_manager = SimpleClientManager()
    server = ResultsSaverServer(
        client_manager=client_manager,
        strategy=strategy,
        results_saver_fn=history_saver,
        run_config=run_config,
    )

    config = ServerConfig(num_rounds=int(run_config.algorithm.num_server_rounds))
    return ServerAppComponents(server=server, config=config)


# Create ServerApp
app = ServerApp(server_fn=server_fn)
