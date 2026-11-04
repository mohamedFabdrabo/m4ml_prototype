"""fedprox: A Flower Baseline."""

from collections import OrderedDict

import torch
from easydict import EasyDict
from torch import nn
from torch.nn.parameter import Parameter
from torch.utils.data import DataLoader

class CIFAR100CNN(nn.Module):
    """A standard CNN capable of handling CIFAR-100 dimensions."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), # 3 input channels (RGB)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Down to 16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Down to 8x8
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes) # num_classes should be 100
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = self.features(input_tensor)
        x = torch.flatten(x, 1)
        return self.classifier(x)

class LogisticRegression(nn.Module):
    """A network for logistic regression using a single fully connected layer.

    As described in the Li et al., 2020 paper :

    [Federated Optimization in Heterogeneous Networks] (

    https://arxiv.org/pdf/1812.06127.pdf)
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(28 * 28, num_classes)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input Tensor that will pass through the network

        Returns
        -------
        torch.Tensor
            The resulting Tensor after it has passed through the network
        """
        output_tensor = self.linear(torch.flatten(input_tensor, 1))
        return output_tensor


def train(
    net: nn.Module,
    trainloader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    proximal_mu: float,
) -> None:
    """Train the network on the training set.

    Parameters
    ----------
    net : nn.Module
        The neural network to train.
    trainloader : DataLoader
        The DataLoader containing the data to train the network on.
    device : torch.device
        The device on which the model should be trained, either 'cpu' or 'cuda'.
    epochs : int
        The number of epochs the model should be trained for.
    learning_rate : float
        The learning rate for the SGD optimizer.
    proximal_mu : float
        Parameter for the weight of the proximal term.
    """
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate, weight_decay=0.001)
    global_params = [val.detach().clone() for val in net.parameters()]
    net.train()
    for _ in range(epochs):
        net = _train_one_epoch(
            net, global_params, trainloader, device, criterion, optimizer, proximal_mu
        )

def _train_one_epoch(
    net: nn.Module,
    global_params: list[Parameter],
    trainloader: DataLoader,
    device: torch.device,
    criterion: torch.nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,  # Changed to Optimizer type hint for flexibility
    proximal_mu: float,
) -> nn.Module:
    """Train for one epoch implementing the FedProx proximal penalty term."""
    net.train()

    for batch in trainloader:
        image_key = "img" if "img" in batch else "image"

        label_key = (
            "fine_label" if "fine_label" in batch
            else ("character" if "character" in batch else "label")
        )

        images, labels = batch[image_key].to(device), batch[label_key].to(device)

        if images.size(0) <= 1:
            continue

        optimizer.zero_grad()

        # Calculate the FedProx proximal regularizer term
        proximal_term = 0.0
        for local_weights, global_weights in zip(
            net.parameters(), global_params, strict=True
        ):
            proximal_term += torch.square((local_weights - global_weights).norm(2))

        # Total Loss = Empirical Loss + Proximal Penalty
        loss = criterion(net(images), labels) + (proximal_mu / 2) * proximal_term
        loss.backward()
        optimizer.step()

    return net

def test(net, testloader, device):
    """Validate the model on the test set safely supporting dynamic keys."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    net.eval()

    if len(testloader) == 0:
        return 0.0, 0.0

    with torch.no_grad():
        for batch in testloader:
            # DYNAMIC FIX: Detect whether to use 'img' (CIFAR) or 'image' (MNIST)
            image_key = "img" if "img" in batch else "image"
            label_key = "fine_label" if "fine_label" in batch else ("character" if "character" in batch else "label")

            images, labels = batch[image_key].to(device), batch[label_key].to(device)

            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total if total > 0 else 0.0
    loss = loss / len(testloader)
    return loss, accuracy

def get_weights(net):
    """Extract model parameters as numpy arrays from state_dict."""
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_weights(net, parameters):
    """Apply parameters to an existing model."""
    params_dict = zip(net.state_dict().keys(), parameters, strict=True)
    state_dict = OrderedDict({k: torch.from_numpy(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def instantiate_model(config: EasyDict):
    """Instantiate the model necessary for the experiment."""
    if config.model.name == "LogisticRegression":
        return LogisticRegression(num_classes=config.model.num_classes)

    # Add router logic for your CIFAR model configuration
    elif config.model.name == "CIFAR100CNN":
        return CIFAR100CNN(num_classes=config.model.num_classes)

    raise ValueError(f"Model type '{config.model.name}' is currently not supported.")
