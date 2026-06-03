import random
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
import flwr as fl

from moon import client
from moon.dataset import get_dataloader
from moon.dataset_preparation import partition_data


@hydra.main(config_path="conf", config_name="base", version_base=None)
def main(cfg: DictConfig) -> None:
    print("--- Starting Client ---")
    print(OmegaConf.to_yaml(cfg))

    # Ensure reproducibility across nodes
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    # We need to know which client partition this specific machine is responsible for.
    # We can pass this via Hydra command line override, e.g., `client_id=0`
    client_id = cfg.get("client_id", None)
    if client_id is None:
        raise ValueError("Please specify a client_id via CLI (e.g., client_id=0)")

    # Partition data identically across machines so client_id fetches correct data indices
    _, _, _, _, net_dataidx_map = partition_data(
        dataset=cfg.dataset.name,
        datadir=cfg.dataset.dir,
        partition=cfg.dataset.partition,
        num_clients=cfg.num_clients,
        beta=cfg.dataset.beta,
    )

    # Fetch ONLY the data loader needed for this machine's designated client_id
    train_dl, test_dl, _, _ = get_dataloader(
        cfg.dataset.name, cfg.dataset.dir, cfg.batch_size, 32, net_dataidx_map[client_id]
    )

    # Recreate the expected list interface for the baseline wrapper mapping
    # (Since baseline gen_client_fn looks up trainloaders[int(cid)])
    # We cheat a bit by populating a dictionary/list index matching our ID
    trainloaders = {client_id: train_dl}
    testloaders = {client_id: test_dl}

    # Generate the factory function
    client_fn = client.gen_client_fn(
        trainloaders=trainloaders,
        testloaders=testloaders,
        cfg=cfg,
    )

    # Instantiating the underlying Flower Client Object for this node
    # Note: gen_client_fn returns a callback function that requires a context or cid string.
    # Passing str(client_id) fetches our specific local client setup.
    flower_client = client_fn(str(client_id))

    # Connect to your actual server's IP address (replace with your server's LAN/Public IP)
    server_ip = cfg.get("server_ip", "127.0.0.1") 
    
    # Start the standalone Flower client execution loop
    fl.client.start_client(
        server_address=f"{server_ip}:8080",
        client=flower_client.to_client() if hasattr(flower_client, "to_client") else flower_client
    )


if __name__ == "__main__":
    main()
