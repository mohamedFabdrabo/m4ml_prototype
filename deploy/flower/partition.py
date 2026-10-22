import argparse
import os
import random
import shutil
import yaml
import argparse

IMAGE_VERSION = "node:v2.0"

def load_local_data(data,instances: str,labels: str,features):
    """Load local .npz file and return a dictionary compatible with Hugging Face."""
    train_dict = {
        "data": data[instances],
        "label": data[labels]
    }
    from datasets import Dataset
    return Dataset.from_dict(train_dict,features=features)

def get_partitioner(dataset, type: str = "dirichlet", alpha: float = 0.1,num_partitions: int = 5, **kwargs):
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
            seed=random.randint(0,10000),
            shuffle=True
        )
    else:
        partitioner = IidPartitioner(num_partitions=num_partitions)

    # Bind the dataset to the partitioner
    partitioner.dataset = dataset
    return partitioner

def prepare_partitions(partitioner,path_to_dict: str):
    for i in range(partitioner.num_partitions):
        partition_path = os.path.join(path_to_dict,f"partition_{i}")
        if not os.path.exists(partition_path):
            partition = partitioner.load_partition(i)
            partition.save_to_disk(partition_path)

def make_partitions(partitioner,path_to_dict: str):
    count = 0
    for pt in partitioner:
        for i in range(pt.num_partitions):
            partition_path = os.path.join(path_to_dict,f"partition_{count}")
            count += 1
            if not os.path.exists(partition_path):
                partition = pt.load_partition(i)
                partition.save_to_disk(partition_path)

def clear_and_make_dir(path:str):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)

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


def create_partitions(file_path:str,dest_path:str,partition_counts:int, alpha_train:float,alpha_test:float,labels):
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

    # 2. Process Training Data
    dt_train = load_local_data(
        data, "train_images", "train_labels", features
    )
    pt_train = get_partitioner(dt_train, alpha=alpha_train, num_partitions=partition_counts)
    prepare_partitions(pt_train, train_dir)
    analyze_partitions(pt_train,alpha_train,save_path=os.path.join(train_dir,"dist_train"))

    # 3. Process Test Data
    dt_test = load_local_data(
        data, "test_images", "test_labels", features
    )
    pt_test = get_partitioner(dt_test, alpha=alpha_test, num_partitions=partition_counts)
    prepare_partitions(pt_test, test_dir)
    analyze_partitions(pt_test,alpha_test,save_path=os.path.join(test_dir,"dist_test"))

    if labels:
        dt_ex = dt_test.filter(lambda dt: dt["label"] in labels)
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
    compose = {
        'name': 'flower_standard',
        'services': {
            'rabbitmq': {
                'image': 'rabbit_plug:management',
                'build': {
                    'context': '../docker/',
                    'dockerfile': 'Dockerfile_rabbit'
                },
                'container_name': 'rabbitmq',
                'networks': ['flwr-network']
            },
            'monitor': {
                'image': 'node:v2.0',
                'build': {
                    'context': '../docker/',
                    'dockerfile': 'Dockerfile_node_pytorch_mon'
                },
                'container_name': 'monitor',
                'networks': ['flwr-network'],
                'depends_on': ['rabbitmq'],
                'environment': ['JAVA_TOOL_OPTIONS=-Xmx512m'],
                'volumes': [
                    '../flower/config.toml:/root/.flwr/config.toml',
                    '../../app/build/install/app:/opt/japp'
                ],
                'command': 'bash -c "/opt/japp/bin/app monitor --rbmq-host=rabbitmq --strictness=0.80 --max-synonyms=10"'
            }
        },
        'networks': {
            'flwr-network': None
        }
    }

    if superlink_address == "superlink":
        compose['services']['superlink'] = {
            'image': 'node:v2.0',
            'container_name': 'superlink',
            'depends_on': ['rabbitmq'],
            'networks': ['flwr-network'],
            'environment': ['JAVA_TOOL_OPTIONS=-Xmx512m'],
            'volumes': [
                '../flower/config.toml:/root/.flwr/config.toml',
                '../../benchmarks/baselines/quickstart-docker:/quickstart-docker',
                f'../flower/cifar-10-batches-py/data/test/partition_{min(9, partition_counts - 1)}:/quickstart-docker/partition_eval',
                '../resources/example_query.rq:/opt/query.rq',
                '../../app/build/install/app:/opt/japp'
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
            'command': 'bash -c "/opt/japp/bin/app server --rbmq-host=rabbitmq --query-path=/opt/query.rq --cmd=\\\"flower-superlink --insecure\\\""'
        }

    for i in range(0, partition_counts):
        node_name = f'super_node_{i}'
        compose['services'][node_name] = {
            'image': 'node:v2.0',
            'networks': ['flwr-network'],
            'depends_on': ['rabbitmq'],
            'environment': ['JAVA_TOOL_OPTIONS=-Xmx512m'],
            'volumes': [
                '../../app/build/install/app:/opt/japp',
                f'../flower/cifar-10-batches-py/data/train/partition_{i}:/partition_train',
                f'../flower/cifar-10-batches-py/data/test/partition_{i}:/partition_eval',
                '../resources/test.ttl:/opt/model.ttl'
            ],
            'deploy': {
                'resources': {
                    'limits': {
                        'cpus': '1.5',
                        'memory': '1.5G'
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
            'command': 'bash -c "/opt/japp/bin/app client --rbmq-host=rabbitmq --model-path=/opt/model.ttl --cmd=\\\"flower-supernode --insecure --superlink localhost:9095\\\""'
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

def generate_flower_compose(partition_counts:int,data_base_path: str,superlink_address: str):
    compose = {
        'name': 'flower_standard',
        'services': {},
        'networks': {
            'flwr-network': None
        }
    }
    if superlink_address == "superlink":
        compose['services']['superlink'] = {
            'image': IMAGE_VERSION,
            'container_name': 'superlink',
            'ports': ['9092:9092'],
            'networks': ['flwr-network'],

            'volumes': [
                './flower/config.toml:/root/.flwr/config.toml',
                './flower/quickstart-docker:/quickstart-docker',
                f'{data_base_path}/data/test/server:/quickstart-docker/partition_eval'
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
            'command': 'bash -c "flower-superlink --insecure & until (echo > /dev/tcp/localhost/9093); do sleep 1; done; flwr run . remote-deployment --stream"'
        }

    for i in range(0, partition_counts):
        node_name = f'supernode_{i}'
        compose['services'][node_name] = {
            'image': IMAGE_VERSION,
            'networks': ['flwr-network'],
            'volumes': [
                f'{data_base_path}/data/train/partition_{i}:/partition_train',
                f'{data_base_path}/data/test/partition_{i}:/partition_eval'
            ],
            'deploy': {
                'resources': {
                    'limits': {
                        'cpus': '1.5',
                        'memory': '1.5G'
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

    with open('flower_standard.yaml', 'w') as f:
        yaml.dump(compose, f, sort_keys=False, default_flow_style=False)

def comma_separated_ints(value):
    try:
        return [int(x) for x in value.split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid comma-separated list of integers")

def main():
    parser = argparse.ArgumentParser(description="Flower Data Partitioning and Docker Gen")

    parser.add_argument("--partition", action="store_true", help="Run the data partitioning logic")
    parser.add_argument("--splits", action="store_true", help="Run the data partitioning logic")
    parser.add_argument("--labels", type=comma_separated_ints,help="e.g., 1,2,3")
    parser.add_argument("--flower", action="store_true", help="Generate the Docker Compose file")
    parser.add_argument("--m4ml", action="store_true", help="Run the data partitioning logic")

    parser.add_argument("--file_path", type=str)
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

    args = parser.parse_args()

    try:
        target_labels = set(args.labels) if args.labels else set()
        nodes = args.nodes * args.sub_nodes if args.nodes is not None and args.sub_nodes is not None else None
        if args.partition:
            create_partitions(
                args.file_path,
                args.dest_path,
                args.nodes,
                args.alpha_train,
                args.alpha_test,
                target_labels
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
            generate_flower_compose(nodes,args.dest_path,args.superlink)
        elif args.m4ml:
            train_ids = get_partition_ids(args.dest_path, "train")
            test_ids = get_partition_ids(args.dest_path, "test")
            if not train_ids or train_ids != test_ids or train_ids != list(range(len(train_ids))):
                raise ValueError("Train and test partitions must have matching, contiguous partition IDs starting at 0")
            output_path = args.compose_output or os.path.join(os.path.dirname(__file__), "..", "compose", "node_standard.generated.yaml")
            generate_m4ml_compose(len(train_ids),args.superlink,output_path)

        print("\n✨ Setup complete!")
    except Exception as e:
        print(f"❌ ERROR: {e}")

if __name__ == "__main__":
    main()
