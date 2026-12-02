"""quickstart-docker: A Flower / PyTorch app."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models.resnet import BasicBlock, ResNet
from torchvision.transforms import Compose, Normalize, ToTensor
from datasets import concatenate_datasets, load_from_disk
from PIL import Image as PILImage
from quickstart_docker.selection_data import split_indices, validate_labels


def partition_fingerprint(path):
    state = json.loads((Path(path) / "state.json").read_text(encoding="utf-8"))
    fingerprint = state["_fingerprint"]
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("training partition fingerprint must be a non-empty string")
    return fingerprint


def seed_randomness(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_client(seed: int, server_round: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")
    if not isinstance(server_round, int) or isinstance(server_round, bool) or server_round < 1:
        raise ValueError("server-round must be a positive integer")
    fingerprint = partition_fingerprint("partition_train")
    digest = hashlib.sha256(f"{seed}:{server_round}:{fingerprint}".encode()).digest()
    seed_randomness(int.from_bytes(digest[:4], "big"))


class Net(ResNet):
    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__(
            BasicBlock, [2, 2, 2, 2], num_classes=num_classes,
            norm_layer=lambda channels: nn.GroupNorm(8, channels),
        )
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.maxpool = nn.Identity()
        # Preserve the classifier key used to reconstruct models from Flower arrays.
        self.fc2 = self.fc
        self.fc = nn.Identity()

    def forward(self, x):
        return self.fc2(super().forward(x))


fds = None  # Cache FederatedDataset

mnist_transforms = Compose([ToTensor(), Normalize((0.1307,), (0.3081,))])
cifar_transforms = Compose([
    ToTensor(),
    Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

def apply_transforms(batch):
    """Convert MNIST or CIFAR images to normalized model inputs."""
    transformed = []
    for image in batch["data"]:
        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(np.asarray(image).astype(np.uint8))
        if image.mode in ("1", "L", "I", "I;16"):
            transformed.append(mnist_transforms(image.convert("L")))
        else:
            transformed.append(cifar_transforms(image.convert("RGB")))
    batch["data"] = transformed
    return batch

def load_train_data(batch_size: int):
    partition = load_from_disk("partition_train")
    validate_labels(partition)
    train_indices, _ = split_indices(partition["label"], partition_fingerprint("partition_train"))
    partition = partition.select(train_indices).with_transform(apply_transforms)
    trainloader = DataLoader(partition,batch_size=batch_size,shuffle=True)
    return trainloader

def load_selection_data(batch_size: int):
    """Build validation data and RDF input from the same split used by clients."""
    partitions = sorted(Path("/partitions_train").glob("partition_*"))
    if len(partitions) != 10 or any(not path.is_dir() for path in partitions):
        raise ValueError("Expected exactly ten CIFAR-100 training partitions")
    metadata, validation = [], []
    for path in partitions:
        partition = load_from_disk(str(path))
        validate_labels(partition)
        fingerprint = partition_fingerprint(path)
        labels = list(partition["label"])
        train_indices, validation_indices = split_indices(labels, fingerprint)
        metadata.append((fingerprint, [labels[index] for index in train_indices]))
        validation.append(partition.select(validation_indices))
    dataset = concatenate_datasets(validation).with_transform(apply_transforms)
    return metadata, DataLoader(dataset, batch_size=batch_size, shuffle=False)

def load_eval_data(batch_size: int):
    eval_path = Path("partition_eval")
    partitions = sorted(
        (
            path
            for path in eval_path.glob("partition_*")
            if path.is_dir() and path.name.removeprefix("partition_").isdigit()
        ),
        key=lambda path: int(path.name.removeprefix("partition_")),
    )
    if partitions:
        partition = concatenate_datasets(
            [load_from_disk(str(path)) for path in partitions]
        )
    else:
        partition = load_from_disk(str(eval_path))
    partition = partition.with_transform(apply_transforms)
    testloader = DataLoader(partition,batch_size=batch_size,shuffle=False)
    return testloader

def load_data(partition_id: int, num_partitions: int,batch_size: int):
    """Load partition CIFAR10 data."""
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )
    partition = fds.load_partition(partition_id)
    partition_train_test = partition.train_test_split(test_size=0.2, seed=42)

    partition_train_test = partition_train_test.with_transform(apply_transforms)
    trainloader = DataLoader(partition_train_test["train"], batch_size=batch_size, shuffle=True)
    testloader = DataLoader(partition_train_test["test"], batch_size=batch_size)
    return trainloader, testloader

def train(net, trainloader, epochs, lr, device, proximal_mu=0.0):
    """Train locally with optional FedProx regularization."""
    if proximal_mu < 0:
        raise ValueError("proximal_mu must be non-negative")

    net.to(device)  # move model to GPU if available
    global_parameters = [parameter.detach().clone() for parameter in net.parameters()]
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr,weight_decay=1e-4)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["data"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            if proximal_mu:
                proximal_term = torch.zeros((), device=device)
                for parameter, global_parameter in zip(net.parameters(), global_parameters):
                    proximal_term += torch.sum((parameter - global_parameter) ** 2)
                loss += (proximal_mu / 2) * proximal_term
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    avg_trainloss = running_loss / (len(trainloader) * epochs)
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["data"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy
