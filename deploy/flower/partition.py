import argparse
import os
import random
import shutil
from pathlib import Path

import yaml

IMAGE_VERSION = "node:v2.0"


def load_local_data(data, instances: str, labels: str, features):
    """Load local .npz file and return a dictionary compatible with Hugging Face."""
    train_dict = {
        "data": data[instances],
        "label": data[labels]
    }
    from datasets import Dataset
    return Dataset.from_dict(train_dict, features=features)


def _to_flower_dataset(dataset, image_column: str, label_column: str, label_names=None):
    """Normalize an image dataset to the data/label schema used by clients."""
    from datasets import ClassLabel, Image

    label_feature = dataset.features[label_column]
    if label_names is None and hasattr(label_feature, "names"):
        label_names = label_feature.names
    if not label_names:
        label_names = sorted({str(value) for value in dataset[label_column]})

    selected = dataset.select_columns([image_column, label_column])
    if image_column != "data":
        selected = selected.rename_column(image_column, "data")
    if label_column != "label":
        selected = selected.rename_column(label_column, "label")
    selected = selected.cast_column("data", Image())
    selected = selected.cast_column("label", ClassLabel(names=list(label_names)))
    return selected


def _load_npz_datasets(file_path: str):
    import numpy as np
    from datasets import ClassLabel, Features, Image

    data = np.load(file_path, allow_pickle=True)
    features = Features({
        "data": Image(),
        "label": ClassLabel(names=data["label_names"].tolist())
    })
    train = load_local_data(data, "train_images", "train_labels", features)
    test = load_local_data(data, "test_images", "test_labels", features)
    return train, test


def _load_torchvision_datasets(dataset_name: str, root: str):
    from datasets import ClassLabel, Features, Image, Dataset

    try:
        from torchvision import datasets as vision_datasets
    except ImportError as exc:
        raise RuntimeError(
            "Loading a local torchvision dataset requires torchvision. "
            "Install the project's image-data dependencies or use an NPZ/"
            "Hugging Face dataset directory."
        ) from exc

    dataset_classes = {
        "cifar100": vision_datasets.CIFAR100,
        "mnist": vision_datasets.MNIST,
    }
    dataset_class = dataset_classes[dataset_name]
    splits = []
    for train_split in (True, False):
        source = dataset_class(root=root, train=train_split, download=False)
        images = source.data
        targets = source.targets
        if hasattr(images, "numpy"):
            images = images.numpy()
        if hasattr(targets, "tolist"):
            targets = targets.tolist()
        features = Features({
            "data": Image(),
            "label": ClassLabel(names=[str(i) for i in range(len(source.classes))])
        })
        splits.append(Dataset.from_dict(
            {"data": images, "label": targets},
            features=features,
        ))
    return tuple(splits)


def load_image_datasets(dataset_name: str, data_path: str | None = None):
    """Load CIFAR-100 or MNIST from disk or download it from Hugging Face."""
    if data_path:
        path = Path(data_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {path}")
        if path.is_file() and path.suffix.lower() == ".npz":
            return _load_npz_datasets(str(path))
        if path.is_dir() and (
            (path / "dataset_dict.json").is_file()
            or (
                (path / "train" / "state.json").is_file()
                and (path / "test" / "state.json").is_file()
            )
        ):
            from datasets import DatasetDict, load_from_disk

            disk_dataset = load_from_disk(str(path))
            if not isinstance(disk_dataset, DatasetDict) or not {
                "train", "test"
            }.issubset(disk_dataset):
                raise ValueError(
                    "A saved Hugging Face dataset directory must contain "
                    "'train' and 'test' splits."
                )
            train_set, test_set = disk_dataset["train"], disk_dataset["test"]
            columns = set(train_set.column_names)
            image_column = next(
                (name for name in ("image", "img", "data") if name in columns),
                None,
            )
            label_column = next(
                (name for name in ("label", "fine_label", "labels") if name in columns),
                None,
            )
            if image_column is None or label_column is None:
                raise ValueError(
                    "Saved dataset splits must include an image column "
                    "('image', 'img', or 'data') and a label column."
                )
            return (
                _to_flower_dataset(train_set, image_column, label_column),
                _to_flower_dataset(test_set, image_column, label_column),
            )
        return _load_torchvision_datasets(dataset_name, str(path))

    from datasets import load_dataset

    dataset_ids = {
        "cifar100": ("uoft-cs/cifar100", "img", "fine_label"),
        "mnist": ("ylecun/mnist", "image", "label"),
    }
    dataset_id, image_column, label_column = dataset_ids[dataset_name]
    dataset = load_dataset(dataset_id)
    return (
        _to_flower_dataset(dataset["train"], image_column, label_column),
        _to_flower_dataset(dataset["test"], image_column, label_column),
    )


def get_partitioner(
    dataset,
    type: str = "dirichlet",
    alpha: float = 0.1,
    num_partitions: int = 5,
    seed: int | None = None,
    **kwargs
):
    """
    Creates and returns a partitioner assigned to the provided dataset.

    Args:
        dataset: The HF Dataset object.
        type: "dirichlet" or "iid".
        num_partitions: Total number of clients.
    """
    from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner
    if type.lower() == "dirichlet":
        alpha = kwargs.get("alpha", alpha)
        partitioner = DirichletPartitioner(
            num_partitions=num_partitions,
            partition_by="label",
            alpha=alpha,
            self_balancing=True,
            seed=seed if seed is not None else random.randint(0, 10000),
            shuffle=True
        )
    else:
        partitioner = IidPartitioner(num_partitions=num_partitions)

    # Bind the dataset to the partitioner
    partitioner.dataset = dataset
    return partitioner

def prepare_partitions(partitioner,path_to_dict: str):
    ensure_directory(path_to_dict)
    for i in range(partitioner.num_partitions):
        partition_path = os.path.join(path_to_dict,f"partition_{i}")
        if not os.path.exists(partition_path):
            partition = partitioner.load_partition(i)
            partition.save_to_disk(partition_path)

def make_partitions(partitioner,path_to_dict: str):
    ensure_directory(path_to_dict)
    count = 0
    for pt in partitioner:
        for i in range(pt.num_partitions):
            partition_path = os.path.join(path_to_dict,f"partition_{count}")
            count += 1
            if not os.path.exists(partition_path):
                partition = pt.load_partition(i)
                partition.save_to_disk(partition_path)

def ensure_directory(path: str):
    os.makedirs(path, exist_ok=True)

def ensure_output_directory(output_path: str):
    ensure_directory(os.path.dirname(os.path.abspath(output_path)))

def clear_and_make_dir(path:str):
    if os.path.exists(path):
        shutil.rmtree(path)
    ensure_directory(path)

def create_splits(file_path:str,dest_path:str,outer_partitions:int,inner_partitions:int, proportion:float,evenness:float,unevenness:float,labels):
    import numpy as np
    from datasets import Features, Image, ClassLabel
    data = np.load(file_path,allow_pickle=True)

    features = Features({
        "data": Image(),
        "label": ClassLabel(names=data["label_names"].tolist())
    })

    base_dir = os.path.join(dest_path,"data")
    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")
    clear_and_make_dir(train_dir)
    clear_and_make_dir(test_dir)

    dt_train = load_local_data(
        data, "train_images", "train_labels", features
    )

    dt_test = load_local_data(
        data, "test_images", "test_labels", features
    )

    pt_train = get_partitioner(dt_train, alpha=10000, num_partitions=outer_partitions)
    pt_test = get_partitioner(dt_test, alpha=10000, num_partitions=outer_partitions)
    partitions_train = []
    partitions_test = []
    limit = outer_partitions*proportion
    for i in range(outer_partitions):
        alpha = evenness if i < limit else unevenness
        partitions_train.append(get_partitioner(pt_train.load_partition(i),alpha=alpha,num_partitions=inner_partitions))
        analyze_partitions(partitions_train[i],alpha,save_path=os.path.join(train_dir,f"dist_train_{i}"))

        partitions_test.append(get_partitioner(pt_test.load_partition(i),alpha=10000,num_partitions=inner_partitions))
        analyze_partitions(partitions_test[i],10000,save_path=os.path.join(test_dir,f"dist_test_{i}"))
    make_partitions(partitions_train,train_dir)
    make_partitions(partitions_test,test_dir)

    if labels:
        dt_ex = dt_test.filter(lambda dt: dt["label"] in labels)
        dt_ex.save_to_disk(os.path.join(test_dir,"server"))


def create_partitions(
    file_path: str | None,
    dest_path: str,
    partition_counts: int,
    alpha_train: float,
    alpha_test: float,
    labels,
    dataset_name: str | None = None,
    seed: int = 42,
):
    if partition_counts < 1:
        raise ValueError("The number of clients must be at least 1.")
    if alpha_train <= 0 or alpha_test <= 0:
        raise ValueError("Dirichlet alpha values must be greater than 0.")
    if dataset_name is None:
        if not file_path or not str(file_path).lower().endswith(".npz"):
            raise ValueError(
                "Choose a dataset with --dataset when the input is not an NPZ file."
            )
        train_set, test_set = _load_npz_datasets(file_path)
    else:
        train_set, test_set = load_image_datasets(dataset_name, file_path)

    base_dir = os.path.join(dest_path, "data")
    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")

    clear_and_make_dir(train_dir)
    clear_and_make_dir(test_dir)

    train_partitioner = get_partitioner(
        train_set, alpha=alpha_train, num_partitions=partition_counts, seed=seed
    )
    prepare_partitions(train_partitioner, train_dir)
    analyze_partitions(
        train_partitioner, alpha_train, save_path=os.path.join(train_dir, "dist_train")
    )

    test_partitioner = get_partitioner(
        test_set, alpha=alpha_test, num_partitions=partition_counts, seed=seed + 1
    )
    prepare_partitions(test_partitioner, test_dir)
    analyze_partitions(
        test_partitioner, alpha_test, save_path=os.path.join(test_dir, "dist_test")
    )

    if labels:
        dt_ex = test_set.filter(lambda dt: dt["label"] in labels)
        dt_ex.save_to_disk(os.path.join(test_dir,"server"))

def analyze_partitions(partitioner, alpha:float, save_path: str = "", show: bool = False):
    import matplotlib.pyplot as plt
    import pandas as pd
    from flwr_datasets.visualization import plot_label_distributions
    """
    Improved printing logic: Prints table to console and handles plot.
    """
    # 1. Generate the distribution data and plot
    fig, ax, df = plot_label_distributions(
        partitioner,
        label_name="label",
        plot_type="bar",
        size_unit="absolute",
        partition_id_axis="x",
        legend=False,
        title=f"Distribution: {type(partitioner).__name__}"
    )

    # 3. Handle File Output
    if save_path:
        ensure_output_directory(save_path)
        plt.savefig(f"{save_path}.png")
        with open(f"{save_path}.txt","w") as f:
            f.write("\n" + "="*60 + "\n")
            f.write(f"PARTITION REPORT: {type(partitioner).__name__} - Alpha: {alpha}\n")
            f.write("="*60 + "\n")

            summary_df = df.transpose()
            totals = summary_df.sum(axis=0).to_frame(name="TOTAL").transpose()
            summary_with_totals = pd.concat([summary_df, totals])

            f.write(summary_with_totals.to_string())
            f.write("\n")

            # Write the Sparsity Section
            zero_counts = (df == 0).sum(axis=1)
            f.write("-" * 60 + "\n")
            f.write(f"Sparsity (Missing classes per partition):\n{zero_counts.to_string()}\n")
            f.write("="*60 + "\n")
        print(f"📊 Analysis saved to: {save_path}")

    if show:
        print("\n" + "="*60)
        print(f"PARTITION REPORT: {type(partitioner).__name__}")
        print("="*60)

        # We transpose the dataframe to make it readable in terminal (Clients as columns)
        summary_df = df.transpose()
        totals = summary_df.sum(axis=0).to_frame(name="TOTAL").transpose()
        summary_with_totals = pd.concat([summary_df, totals])
        print(summary_with_totals)

        # Calculate and print sparsity (how many classes are missing per client)
        # A value of 0 in the DF means a client is missing that class
        zero_counts = (df == 0).sum(axis=1)
        print("-" * 60)
        print(f"Sparsity (Missing classes per partition):\n{zero_counts}")
        print("="*60 + "\n")
        ax.legend(title="Labels",loc='upper left', bbox_to_anchor=(1.02, 0.7))
        plt.tight_layout()
        plt.show()

    plt.close(fig) # Memory management
    return df

def generate_m4ml_compose(partition_counts:int,superlink_address: str,output_path: str):
    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    compose_dir = os.path.dirname(os.path.abspath(output_path))
    ensure_directory(compose_dir)

    def host_path(*parts):
        return os.path.relpath(os.path.join(repo_dir, *parts), compose_dir).replace(os.sep, "/")

    compose = {
        'name': 'flower_standard',
        'services': {
            'toxiproxy': {
                'image': 'ghcr.io/shopify/toxiproxy:latest',
                'container_name': 'toxiproxy',
                'networks': ['flwr-network'],
                'depends_on': ['rabbitmq'],
                'volumes': [
                    f'{host_path("deploy", "resources", "proxies.json")}:/config/toxiproxy.json:ro'
                ],
                'command': [
                    '-proxy-metrics=true',
                    '-runtime-metrics=true',
                    '-host=0.0.0.0',
                    '-config=/config/toxiproxy.json'
                ]
            },
            'toxiproxy_side_car': {
                'image': 'alpine/curl:8.19.0',
                'container_name': 'toxiproxy_side_car',
                'networks': ['flwr-network'],
                'depends_on': {
                    'toxiproxy': {'condition': 'service_started'}
                },
                'volumes': [
                    '${TOXICS_PROFILE_DIR:-'
                    f'{host_path("deploy", "resources", "toxic_profiles", "default")}'
                    '}:/config/toxics:ro'
                ],
                'entrypoint': [
                    'sh',
                    '-c',
                    'set -eu; while ! wget -q --spider http://toxiproxy:8474/version; '
                    'do sleep 0.5; done; for file in /config/toxics/*.json; do '
                    '[ -f "$$file" ] || continue; '
                    'curl -fsS -X POST http://toxiproxy:8474/proxies/rabbitmq-proxy/toxics '
                    '-H "Content-Type: application/json" -d "@$$file"; done'
                ]
            },
            'prometheus': {
                'image': 'prom/prometheus:latest',
                'container_name': 'prometheus',
                'depends_on': ['toxiproxy'],
                'volumes': [
                    f'{host_path("deploy", "resources", "prometheus.yml")}:/etc/prometheus/prometheus.yml',
                    'prometheus-data:/prometheus'
                ],
                'ports': ['127.0.0.1:9090:9090'],
                'command': [
                    '--config.file=/etc/prometheus/prometheus.yml',
                    '--storage.tsdb.path=/prometheus'
                ],
                'networks': ['flwr-network']
            },
            'rabbitmq': {
                'image': 'rabbit_plug:management',
                'build': {
                    'context': host_path('deploy', 'docker'),
                    'dockerfile': 'Dockerfile_rabbit'
                },
                'container_name': 'rabbitmq',
                'networks': ['flwr-network']
            },
            'monitor': {
                'image': 'node:v2.0',
                'build': {
                    'context': host_path('deploy', 'docker'),
                    'dockerfile': 'Dockerfile_node_pytorch_mon'
                },
                'container_name': 'monitor',
                'networks': ['flwr-network'],
                'depends_on': ['rabbitmq'],
                'environment': ['JAVA_TOOL_OPTIONS=-Xmx512m'],
                'volumes': [
                    f'{host_path("deploy", "flower", "config.toml")}:/root/.flwr/config.toml',
                    f'{host_path("app", "build", "install", "app")}:/opt/japp'
                ],
                'command': 'bash -c "/opt/japp/bin/app monitor --rbmq-host=rabbitmq --strictness=0.80 --max-synonyms=10"'
            }
        },
        'networks': {
            'flwr-network': None
        },
        'volumes': {
            'prometheus-data': None
        }
    }

    if superlink_address == "superlink":
        compose['services']['superlink'] = {
            'image': 'node:v2.0',
            'container_name': 'superlink',
            'depends_on': ['rabbitmq'],
            'networks': ['flwr-network'],
            'environment': [
                'JAVA_TOOL_OPTIONS=-Xmx512m',
                'FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1',
                'M4ML_LOG_DIR=/var/log/m4ml'
            ],
            'volumes': [
                f'{host_path("deploy", "flower", "config.toml")}:/root/.flwr/config.toml',
                f'{host_path("benchmarks", "baselines", "quickstart-docker")}:/quickstart-docker',
                f'{host_path("deploy", "flower", "cifar-10-batches-py", "data", "test")}:/quickstart-docker/partition_eval',
                f'{host_path("deploy", "resources", "example_query.rq")}:/opt/query.rq',
                f'{host_path("app", "build", "install", "app")}:/opt/japp',
                f'{host_path("deploy", "compose", "logs")}:/var/log/m4ml'
            ],
            'deploy': {
                'resources': {
                    'reservations': {
                        'devices': [{
                            'driver': 'nvidia',
                            'count': 'all',
                            'capabilities': ['gpu']
                        }]
                    }
                }
            },
            'working_dir': '/quickstart-docker',
            'command': 'bash -c "/opt/japp/bin/app server --rbmq-host=rabbitmq --query-path=/opt/query.rq --cmd=\\\"flower-superlink --insecure --host 0.0.0.0 --port 9093\\\""'
        }

    for i in range(0, partition_counts):
        node_name = f'super_node_{i}'
        compose['services'][node_name] = {
            'image': 'node:v2.0',
            'networks': ['flwr-network'],
            'depends_on': {
                'toxiproxy_side_car': {'condition': 'service_completed_successfully'}
            },
            'environment': ['JAVA_TOOL_OPTIONS=-Xmx512m'],
            'volumes': [
                f'{host_path("app", "build", "install", "app")}:/opt/japp',
                f'{host_path("deploy", "flower", "cifar-10-batches-py", "data", "train", f"partition_{i}")}:/partition_train',
                f'{host_path("deploy", "flower", "cifar-10-batches-py", "data", "test", f"partition_{i}")}:/partition_eval',
                f'{host_path("deploy", "resources", "test.ttl")}:/opt/model.ttl'
            ],
            'deploy': {
                'resources': {
                    'limits': {
                        'cpus': '1.5',
                        'memory': '2G'
                    },
                    'reservations': {
                        'devices': [{
                            'driver': 'nvidia',
                            'count': 'all',
                            'capabilities': ['gpu']
                        }]
                    }
                }
            },
            'command': 'bash -c "/opt/japp/bin/app client --rbmq-host=toxiproxy --model-path=/opt/model.ttl --cmd=\\\"flower-supernode --insecure --superlink localhost:9095\\\""'
        }

    with open(output_path, 'w') as f:
        yaml.dump(compose, f, sort_keys=False, default_flow_style=False)

def get_partition_ids(data_base_path: str, split: str):
    split_path = os.path.join(data_base_path, "data", split)
    partition_ids = []
    for name in os.listdir(split_path):
        prefix = "partition_"
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            partition_path = os.path.join(split_path, name)
            if os.path.isdir(partition_path):
                partition_ids.append(int(name[len(prefix):]))
    return sorted(partition_ids)

def generate_flower_compose(
    partition_counts: int,
    data_base_path: str,
    superlink_address: str,
    output_path: str,
    algorithm: str = "FedAvg",
):
    if algorithm not in {"FedAvg", "FedProx"}:
        raise ValueError(f"Unsupported Flower algorithm: {algorithm}")
    ensure_output_directory(output_path)
    compose_dir = os.path.dirname(os.path.abspath(output_path))
    deploy_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    repo_dir = os.path.dirname(deploy_dir)
    data_dir = os.path.abspath(os.path.join(data_base_path, "data"))
    compose_name = os.path.splitext(os.path.basename(output_path))[0].replace("-", "_")
    proximal_mu = "1.0" if algorithm == "FedProx" else "0.0"

    def compose_path(path: str) -> str:
        return os.path.relpath(path, compose_dir).replace(os.sep, "/")

    compose = {
        'name': compose_name,
        'services': {},
        'networks': {
            'flwr-network': None
        }
    }
    if superlink_address == "superlink":
        compose['services']['superlink'] = {
            'image': IMAGE_VERSION,
            'networks': ['flwr-network'],
            'environment': [
                'FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1',
                f'M4ML_ALGORITHM={algorithm}',
                f'M4ML_PROXIMAL_MU={proximal_mu}'
            ],
            'volumes': [
                f'{compose_path(os.path.join(deploy_dir, "flower", "config.toml"))}:/root/.flwr/config.toml',
                f'{compose_path(os.path.join(repo_dir, "benchmarks", "baselines", "quickstart-docker"))}:/quickstart-docker',
                f'{compose_path(os.path.join(data_dir, "test"))}:/quickstart-docker/partition_eval'
            ],
            'deploy': {
                'resources': {
                    'reservations': {
                        'devices': [{
                            'driver': 'nvidia',
                            'count': 'all',
                            'capabilities': ['gpu']
                        }]
                    }
                }
            },
            'working_dir': '/quickstart-docker',
            'healthcheck': {
                'test': [
                    'CMD',
                    'python',
                    '-c',
                    "import socket; socket.create_connection(('127.0.0.1', 9093), 2).close()"
                ],
                'interval': '5s',
                'timeout': '3s',
                'retries': 20,
                'start_period': '10s'
            },
            'command': [
                'bash',
                '-lc',
                """set -e
flower-superlink --insecure --host 0.0.0.0 --port 9093 &
superlink_pid=$!
cleanup() {
  kill "$$superlink_pid" 2>/dev/null || true
  wait "$$superlink_pid" 2>/dev/null || true
}
trap cleanup EXIT
until python -c "import socket; socket.create_connection(('127.0.0.1', 9093), 2).close()" 2>/dev/null; do
  if ! kill -0 "$$superlink_pid" 2>/dev/null; then
    wait "$$superlink_pid"
    exit 1
  fi
  sleep 1
done
echo "[M4ML] Flower run CLI started"
set +e
flwr run . remote-deployment --stream
run_exit_code=$?
set -e
echo "[M4ML] Flower run CLI exited with code $$run_exit_code"
wait "$$superlink_pid"
"""
            ]
        }

    for i in range(0, partition_counts):
        node_name = f'super_node_{i}'
        compose['services'][node_name] = {
            'image': IMAGE_VERSION,
            'networks': ['flwr-network'],
            'volumes': [
                f'{compose_path(os.path.join(data_dir, "train", f"partition_{i}"))}:/partition_train',
                f'{compose_path(os.path.join(data_dir, "test", f"partition_{i}"))}:/partition_eval'
            ],
            'deploy': {
                'resources': {
                    'limits': {
                        'cpus': '1.5',
                        'memory': '2G'
                    },
                    'reservations': {
                        'devices': [{
                            'driver': 'nvidia',
                            'count': 'all',
                            'capabilities': ['gpu']
                        }]
                    }
                }
            },
            'command': f'flower-supernode --insecure --superlink {superlink_address}:9092'
        }
        if superlink_address == "superlink":
            compose['services'][node_name]['depends_on'] = {
                'superlink': {
                    'condition': 'service_healthy'
                }
            }

    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(compose, f, sort_keys=False, default_flow_style=False)

def comma_separated_ints(value):
    try:
        return [int(x) for x in value.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid comma-separated list of integers")

def main():
    parser = argparse.ArgumentParser(description="Flower Data Partitioning and Docker Gen")

    parser.add_argument(
        "--partition", action="store_true", help="Create train/test client partitions"
    )
    parser.add_argument("--splits", action="store_true", help="Run the data partitioning logic")
    parser.add_argument("--labels", type=comma_separated_ints,help="e.g., 1,2,3")
    parser.add_argument(
        "--dataset", choices=["cifar100", "mnist"],
        help="Dataset to partition (required for downloads and local directories)",
    )
    parser.add_argument(
        "--data-path",
        dest="data_path",
        help="Local NPZ, saved Hugging Face dataset directory, or torchvision data root; "
             "omit to download the selected dataset",
    )
    parser.add_argument("--clients", type=int, help="Number of client partitions")
    parser.add_argument("--alpha", type=float, help="Dirichlet alpha for train and test")
    parser.add_argument("--output-dir", help="Output directory containing the data/ partitions")
    parser.add_argument("--seed", type=int, default=42, help="Partition seed (default: 42)")
    parser.add_argument("--flower", action="store_true", help="Generate the Flower baseline Compose file")
    parser.add_argument("--flower-algorithm", choices=["FedAvg", "FedProx"], default="FedAvg",
                        help="Algorithm selected by the Flower baseline Compose file")
    parser.add_argument("--m4ml", action="store_true", help="Generate the M4ML Compose file")

    parser.add_argument("--file_path", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--dest_path", type=str)
    parser.add_argument("--superlink", type=str)
    parser.add_argument("--nodes", type=int )
    parser.add_argument("--alpha_train", type=float)
    parser.add_argument("--alpha_test", type=float)

    parser.add_argument("--sub_nodes", type=int )
    parser.add_argument("--proportion", type=float )
    parser.add_argument("--alpha_even", type=float )
    parser.add_argument("--alpha_uneven", type=float )
    parser.add_argument("--compose_output", type=str)
    parser.add_argument("--flower_output", type=str)

    args = parser.parse_args()

    try:
        target_labels = set(args.labels) if args.labels else set()
        nodes = args.nodes * args.sub_nodes if args.nodes is not None and args.sub_nodes is not None else None
        if args.partition:
            data_path = args.data_path or args.file_path
            output_dir = args.output_dir or args.dest_path
            client_count = args.clients if args.clients is not None else args.nodes
            alpha_train = args.alpha if args.alpha is not None else args.alpha_train
            alpha_test = args.alpha if args.alpha is not None else args.alpha_test
            if not data_path and not args.dataset:
                raise ValueError("--partition requires --dataset or --data-path to an NPZ file.")
            if not output_dir:
                raise ValueError("--partition requires --output-dir.")
            if client_count is None:
                raise ValueError("--partition requires --clients.")
            if alpha_train is None or alpha_test is None:
                raise ValueError("--partition requires --alpha.")
            create_partitions(
                data_path,
                output_dir,
                client_count,
                alpha_train,
                alpha_test,
                target_labels,
                dataset_name=args.dataset,
                seed=args.seed,
            )
        elif args.splits:
            create_splits(
                args.file_path,
                args.dest_path,
                args.nodes,
                args.sub_nodes,
                args.proportion,
                args.alpha_even,
                args.alpha_uneven,
                target_labels
            )

        if args.flower:
            output_dir = args.output_dir or args.dest_path
            if output_dir is None or args.superlink is None:
                raise ValueError("--flower requires --output-dir/--dest_path and --superlink")
            train_ids = get_partition_ids(output_dir, "train")
            test_ids = get_partition_ids(output_dir, "test")
            if not train_ids or train_ids != test_ids or train_ids != list(range(len(train_ids))):
                raise ValueError("Train and test partitions must have matching, contiguous partition IDs starting at 0")
            output_path = args.flower_output or os.path.join(os.path.dirname(__file__), "..", "compose", "flower_standard.generated.yaml")
            generate_flower_compose(
                len(train_ids), output_dir, args.superlink, output_path, args.flower_algorithm
            )
        if args.m4ml:
            if args.dest_path is None:
                raise ValueError("--m4ml requires --dest_path")
            train_ids = get_partition_ids(args.dest_path, "train")
            test_ids = get_partition_ids(args.dest_path, "test")
            if not train_ids or train_ids != test_ids or train_ids != list(range(len(train_ids))):
                raise ValueError("Train and test partitions must have matching, contiguous partition IDs starting at 0")
            output_path = args.compose_output or os.path.join(os.path.dirname(__file__), "..", "compose", "node-compose", "node_standard.generated.yaml")
            generate_m4ml_compose(len(train_ids),args.superlink,output_path)

        print("\n✨ Setup complete!")
    except (ValueError, RuntimeError) as e:
        parser.error(str(e))

if __name__ == "__main__":
    main()
