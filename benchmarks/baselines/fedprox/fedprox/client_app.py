"""client_app.py: Unified client application module managing FedProx and FedBN runtimes."""

from collections import OrderedDict
import numpy as np
import torch
import pickle
from torch.utils.data import DataLoader
from typing import Any

from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
from flwr.common.typing import NDArrays, Scalar

from .dataset import load_data
from .model import get_weights, instantiate_model, set_weights, test, train
from .utils import context_to_easydict
from flwr.common import Context, ConfigRecord


class FlowerClient(NumPyClient):  # pylint: disable=too-many-instance-attributes
    """A standard client architecture extending support for FedProx and FedBN execution states."""

    def __init__(
        self,
        net: torch.nn.Module,
        trainloader: DataLoader,
        valloader: DataLoader,
        num_epochs: int,
        learning_rate: float,
        straggler_schedule: np.ndarray,
        configs: dict,
        client_state: Any = None
    ) -> None:
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.straggler_schedule = straggler_schedule
        self.configs = configs
        self.client_state = client_state
        self.algorithm_name = str(configs.run_config.algorithm.name).lower()
        
        self.net.to(self.device)

    def _save_local_bn_layers(self) -> None:
        """Isolate and serialize BN tracking metrics safely into a ConfigRecord."""
        if self.client_state is not None:
            bn_state = {
                name: val.cpu().numpy()
                for name, val in self.net.state_dict().items()
                if "bn" in name
            }
            # Wrap the pickled dictionary inside a ConfigRecord to pass type checking
            serialized_bytes = pickle.dumps(bn_state)
            self.client_state["local_batch_norm"] = ConfigRecord({"bn_bytes": serialized_bytes})

    def _load_local_bn_layers(self) -> None:
        """Reload persistent local tracking weights into model state dictionaries from a ConfigRecord."""
        if self.client_state is not None and "local_batch_norm" in self.client_state:
            # Unpack the ConfigRecord object wrapper
            config_record = self.client_state["local_batch_norm"]
            raw_data = config_record["bn_bytes"]

            bn_state_np = pickle.loads(raw_data)

            # Rehydrate parameters back to device tensors
            bn_state_tensors = {
                k: torch.tensor(v).to(self.device)
                for k, v in bn_state_np.items()
            }
            self.net.load_state_dict(bn_state_tensors, strict=False)

    def get_client_weights(self) -> NDArrays:
        """Extract weights safely based on algorithm specifications."""
        if self.algorithm_name == "fedbn":
            self._save_local_bn_layers()
            return [val.cpu().numpy() for name, val in self.net.state_dict().items() if "bn" not in name]
        
        return get_weights(self.net)

    def set_client_weights(self, parameters: NDArrays) -> None:
        """Apply received parameters without overwriting isolated local layers."""
        if self.algorithm_name == "fedbn":
            # Filter out BN layers when assigning parameters from the server
            keys = [k for k in self.net.state_dict().keys() if "bn" not in k]
            params_dict = zip(keys, parameters, strict=True)
            state_dict = OrderedDict({k: torch.tensor(v).to(self.device) for k, v in params_dict})
            
            self.net.load_state_dict(state_dict, strict=False)
            self._load_local_bn_layers()
        else:
            set_weights(self.net, parameters)


    def fit(self, parameters: NDArrays, config: dict[str, Scalar]):
        """Implement distributed fit function supporting straggler simulation."""
        self.set_client_weights(parameters)

        current_round = int(config["current_round"]) if "current_round" in config else int(config.get("round", 1))
        is_straggler = False
        
        if self.straggler_schedule[current_round - 1] and self.num_epochs > 1:
            num_epochs = np.random.randint(1, self.num_epochs)
            if hasattr(self.configs.run_config.fit, 'drop_client') and self.configs.run_config.fit.drop_client:
                is_straggler = True
                return (
                    self.get_client_weights(),
                    len(self.trainloader.dataset),
                    {"is_straggler": True, "accuracy": 0.0}, # Guard: Always return accuracy structure
                )
        else:
            num_epochs = self.num_epochs

        # Local training loop
        train(
            net=self.net,
            trainloader=self.trainloader,
            device=self.device,
            epochs=num_epochs,
            learning_rate=self.learning_rate,
            proximal_mu=float(self.configs.run_config.algorithm.mu),
            algorithm_name=self.algorithm_name
        )

        # Optional: compute local training accuracy if required by server fit aggregation
        _, accuracy = test(self.net, self.trainloader, self.device)

        return self.get_client_weights(), len(self.trainloader.dataset), {"is_straggler": is_straggler, "accuracy": float(accuracy)}

    def evaluate(self, parameters: NDArrays, config: dict[str, Scalar]) -> tuple[float, int, dict]:
        """Implement distributed evaluation for a given client."""
        self.set_client_weights(parameters)
        loss, accuracy = test(self.net, self.valloader, self.device)
        return float(loss), len(self.valloader.dataset), {"accuracy": float(accuracy)}


def client_fn(context: Context):
    """Construct a Client that will be run in a ClientApp supporting FedProx and FedBN."""
    configs = context_to_easydict(context)
    algorithm_name = str(configs.run_config.algorithm.name).lower()

    net = instantiate_model(config=configs.run_config)

    num_partitions = configs.run_config.algorithm.num_clients
    partition_id = int(configs.node_config.partition_id)
    local_epochs = configs.run_config.algorithm.local_epochs
    num_rounds = configs.run_config.algorithm.num_server_rounds
    stragglers = configs.run_config.algorithm.stragglers_fraction
    learning_rate = configs.run_config.algorithm.learning_rate

    np.random.seed(partition_id)
    straggler_schedule = np.transpose(
        np.random.choice([0, 1], size=(num_rounds, 1), p=[1 - stragglers, stragglers])
    )[0]

    trainloader, valloader = load_data(
        dataset_config=configs.run_config.dataset,
        partition_id=partition_id,
        num_partitions=num_partitions,
        algorithm_name=configs.run_config.algorithm.name,
    )

    # Bind state conditionally based on runtime algorithm target
    client_state = context.state if algorithm_name == "fedbn" else None

    return FlowerClient(
        net=net,
        trainloader=trainloader,
        valloader=valloader,
        num_epochs=local_epochs,
        learning_rate=learning_rate,
        straggler_schedule=straggler_schedule,
        configs=configs,
        client_state=client_state,
    ).to_client()


app = ClientApp(client_fn)
