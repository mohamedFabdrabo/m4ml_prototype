"""dataset.py: Unified data pipeline supporting FedProx and FedBN transforms."""

import os
import numpy as np
from datasets import DatasetDict, load_dataset
from easydict import EasyDict
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DistributionPartitioner
from flwr_datasets.preprocessor import Preprocessor
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor, Grayscale

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

FDS = None  # Cache FederatedDataset

# --- STRATEGY TRANSLATION HOOKS ---
# Standard 1-Channel FedProx configuration
MNIST_FEDPROX_TRANSFORMS = Compose([
    ToTensor(), 
    Normalize((0.1307,), (0.3081,))
])

# Official 3-Channel FedBN specification
MNIST_FEDBN_TRANSFORMS = Compose([
    Grayscale(num_output_channels=3),
    ToTensor(),
    Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

CIFAR100_TRANSFORMS = Compose([
    ToTensor(),
    Normalize(mean=[0.5071, 0.4865, 0.4409], std=[0.2673, 0.2564, 0.2762])
])


class FEMNISTFilter(Preprocessor):
    """A Preprocessor class that filters the FEMNIST data."""

    def __call__(self, dataset: DatasetDict) -> DatasetDict:
        allowed_labels = list(range(10))
        filtered_dataset = dataset.filter(
            lambda example: example["character"] in allowed_labels
        )
        return filtered_dataset


def get_transform_callback(algorithm_name: str):
    """Generate dynamic transform routing based on target strategy scope."""
    is_fedbn = str(algorithm_name).lower() == "fedbn"

    def apply_transforms(batch):
        # CIFAR-100 handling remains completely unchanged
        if "img" in batch:
            batch["img"] = [CIFAR100_TRANSFORMS(img) for img in batch["img"]]
        
        # MNIST or FEMNIST conditional data normalization selection
        elif "image" in batch:
            if is_fedbn:
                batch["image"] = [MNIST_FEDBN_TRANSFORMS(img) for img in batch["image"]]
            else:
                batch["image"] = [MNIST_FEDPROX_TRANSFORMS(img) for img in batch["image"]]

        return batch

    return apply_transforms


def process_femnist(dataset):
    """Process FEMNIST when setting up centralised test data."""
    return dataset.filter(lambda example: example["character"] in list(range(10)))


def load_data(
    dataset_config: EasyDict,
    partition_id: int,
    num_partitions: int,
    algorithm_name: str = "FedProx"
):
    """Load and partition data completely offline with strategy tracking."""
    global FDS  # pylint: disable=global-statement
    if FDS is None:
        rng = np.random.default_rng(dataset_config.seed)

        num_labels = dataset_config.num_unique_labels
        labels_per_partition = dataset_config.num_unique_labels_per_partition

        if "alpha" in dataset_config and dataset_config.alpha is not None:
            expected_columns = int((num_partitions * labels_per_partition) / num_labels)
            distribution_array = rng.dirichlet(
                alpha=[dataset_config.alpha] * expected_columns,
                size=num_labels
            )
        else:
            distribution_array = rng.lognormal(
                dataset_config.mu,
                dataset_config.sigma,
                (num_partitions * dataset_config.num_unique_labels_per_partition),
            )
            distribution_array = distribution_array.reshape((num_labels, -1))

        if "cifar100" in str(dataset_config.path).lower():
            label_key = "fine_label"
        elif "femnist" in str(dataset_config.path).lower():
            label_key = "character"
        else:
            label_key = "label"

        partitioner = DistributionPartitioner(
            distribution_array=distribution_array,
            num_partitions=num_partitions,
            num_unique_labels_per_partition=labels_per_partition,
            partition_by=label_key,
            preassigned_num_samples_per_label=dataset_config.preassigned_num_samples_per_label,
        )

        if "ylecun/mnist" in str(dataset_config.path).lower():
            dataset_path = "/data/mnist"
        elif "cifar100" in str(dataset_config.path).lower():
            dataset_path = "/data/cifar"
        else:
            dataset_path = dataset_config.path

        if "femnist" in dataset_path:
            FDS = FederatedDataset(
                dataset=dataset_path,
                partitioners={"train": partitioner},
                preprocessor=FEMNISTFilter(),
            )
        else:
            FDS = FederatedDataset(
                dataset="parquet",
                partitioners={"train": partitioner},
                **{"data_dir": dataset_path}
            )

    partition = FDS.load_partition(partition_id)

    partition_train_test = partition.train_test_split(
        test_size=dataset_config.val_ratio, seed=dataset_config.seed
    )

    # Bind the correct transform logic
    transform_fn = get_transform_callback(algorithm_name)
    partition_train_test = partition_train_test.with_transform(transform_fn)
    
    return (
        DataLoader(
            partition_train_test["train"],
            batch_size=dataset_config.batch_size,
            shuffle=True,
        ),
        DataLoader(
            partition_train_test["test"],
            batch_size=dataset_config.batch_size,
        ),
    )


def prepare_test_loader(dataset_config: EasyDict, algorithm_name: str = "FedProx"):
    """Generate the dataloader for the test set from local mount volumes."""
    path_str = str(dataset_config.path).lower()
    transform_fn = get_transform_callback(algorithm_name)

    if "cifar100" in path_str:
        test_dataset = load_dataset(
            path="parquet",
            data_dir="/data/cifar",
            split="test"
        ).with_transform(transform_fn)

    elif "ylecun/mnist" in path_str or "mnist" in path_str:
        test_dataset = load_dataset(
            path="parquet",
            data_dir="/data/mnist",
            split="test"
        ).with_transform(transform_fn)

    else:
        raise ValueError(f"Unknown dataset path configuration: {dataset_config.path}")

    return DataLoader(test_dataset, batch_size=dataset_config.batch_size)
