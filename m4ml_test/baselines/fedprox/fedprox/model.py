"""model.py: Supporting FedProx and FedBN model architectures."""

from collections import OrderedDict
import torch
from easydict import EasyDict
from torch import nn
from torch.nn.parameter import Parameter
from torch.utils.data import DataLoader


class FedBNCNN(nn.Module):
    """CNN model proposed in the FedBN paper with explicit 3-channel input."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 5, 1, 2)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 5, 1, 2)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 5, 1, 2)
        self.bn3 = nn.BatchNorm2d(128)

        self.fc1 = nn.Linear(6272, 2048)
        self.bn4 = nn.BatchNorm1d(2048)
        self.fc2 = nn.Linear(2048, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass matching official paper specifications."""
        # For MNIST/FEMNIST which have 1 channel, we dynamically broadcast to 3 channels
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        x = nn.functional.relu(self.bn1(self.conv1(x)))
        x = nn.functional.max_pool2d(x, 2)

        x = nn.functional.relu(self.bn2(self.conv2(x)))
        x = nn.functional.max_pool2d(x, 2)

        x = nn.functional.relu(self.bn3(self.conv3(x)))

        x = x.view(x.shape[0], -1)

        x = self.fc1(x)
        x = self.bn4(x)
        x = nn.functional.relu(x)

        x = self.fc2(x)
        x = self.bn5(x)
        x = nn.functional.relu(x)

        x = self.fc3(x)
        return x


class CIFAR100CNN(nn.Module):
    """A standard CNN capable of handling CIFAR-100 dimensions."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        x = self.features(input_tensor)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class LogisticRegression(nn.Module):
    """A network for logistic regression using a single fully connected layer."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(28 * 28, num_classes)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        # For multi-channel images like FedBNCNN inputs, flatten cleanly
        return self.linear(torch.flatten(input_tensor, 1))


def train(
    net: nn.Module,
    trainloader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    proximal_mu: float,
    algorithm_name: str = "FedProx"
) -> tuple[float, float]:
    """Train the network on the training set, computing loss metrics securely."""
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate, weight_decay=0.001)
    
    # Isolate global target parameters safely based on the algorithm's constraints
    if algorithm_name.lower() == "fedbn":
        global_params = [
            val.detach().clone() for name, val in net.named_parameters() if "bn" not in name
        ]
    else:
        global_params = [val.detach().clone() for val in net.parameters()]
        
    net.to(device)
    net.train()
    
    total_loss = 0.0
    correct = 0
    total = 0

    for _ in range(epochs):
        net, epoch_loss, epoch_corr, epoch_tot = _train_one_epoch(
            net, global_params, trainloader, device, criterion, optimizer, proximal_mu, algorithm_name
        )
        total_loss += epoch_loss
        correct += epoch_corr
        total += epoch_tot

    return total_loss / epochs, (correct / total if total > 0 else 0.0)


def _train_one_epoch(
    net: nn.Module,
    global_params: list[Parameter],
    trainloader: DataLoader,
    device: torch.device,
    criterion: torch.nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    proximal_mu: float,
    algorithm_name: str
) -> tuple[nn.Module, float, int, int]:
    """Train for one epoch implementing the dynamic proximal penalty term."""
    net.train()
    running_loss = 0.0
    correct = 0
    total = 0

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
        outputs = net(images)

        # Calculate the proximal regularizer term
        proximal_term = 0.0
        if proximal_mu > 0.0:
            if algorithm_name.lower() == "fedbn":
                # Filter out batch norm weights when calculating drift penalty
                local_params = [val for name, val in net.named_parameters() if "bn" not in name]
            else:
                local_params = list(net.parameters())

            for local_weights, global_weights in zip(local_params, global_params, strict=True):
                proximal_term += torch.square((local_weights - global_weights).norm(2))

        # Total Loss = Loss + Proximal Penalty
        loss = criterion(outputs, labels) + (proximal_mu / 2) * proximal_term
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return net, running_loss / len(trainloader), correct, total


def test(net: nn.Module, testloader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Validate the model on the test set safely supporting dynamic keys."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    net.eval()

    if len(testloader) == 0:
        return 0.0, 0.0

    with torch.no_grad():
        for batch in testloader:
            image_key = "img" if "img" in batch else "image"
            label_key = (
                "fine_label" if "fine_label" in batch 
                else ("character" if "character" in batch else "label")
            )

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


def instantiate_model(config: EasyDict) -> nn.Module:
    """Instantiate the model necessary for the experiment."""
    model_name = config.model.name.lower()
    num_classes = int(config.model.num_classes)

    if model_name == "logisticregression":
        return LogisticRegression(num_classes=num_classes)
    elif model_name == "cifar100cnn":
        return CIFAR100CNN(num_classes=num_classes)
    elif model_name in ["fedbncnn", "cnnmodel"]:
        return FedBNCNN(num_classes=num_classes)

    raise ValueError(f"Model type '{config.model.name}' is currently not supported.")
