"""quickstart-docker: A Flower / PyTorch app."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import Compose, Normalize, ToTensor
from datasets import load_from_disk
from PIL import Image

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1 = nn.GroupNorm(8,64) # Stabilizes training
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.GroupNorm(8,128)
        self.pool = nn.MaxPool2d(2, 2)

        # Adjust linear layer input size based on 2 pooling layers (32/2/2 = 8)
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


fds = None  # Cache FederatedDataset

pytorch_transforms = Compose([ToTensor(), Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])

def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["data"] = [pytorch_transforms(Image.fromarray(np.array(img).astype(np.uint8))) for img in batch["data"]]
    # batch["data"] = [pytorch_transforms(img) for img in batch["data"]]
    return batch

def load_train_data():
    partition = load_from_disk("partition_train").with_transform(apply_transforms)
    trainloader = DataLoader(partition,batch_size=32,shuffle=True)
    return trainloader

def load_eval_data():
    partition = load_from_disk("partition_eval").with_transform(apply_transforms)
    testloader = DataLoader(partition,batch_size=32,shuffle=False)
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
