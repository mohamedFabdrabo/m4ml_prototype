import time
import os
import socket
import re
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
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    # Partition data identically across machines so client_id fetches correct data indices
    _, _, _, _, net_dataidx_map = partition_data(
        dataset=cfg.dataset.name,
        datadir=cfg.dataset.dir,
        partition=cfg.dataset.partition,
        num_clients=cfg.num_clients,
        beta=cfg.dataset.beta,
    )

    client_id = np.random.randint(0,cfg.num_clients )
    train_dl, test_dl, _, _ = get_dataloader(
        cfg.dataset.name, cfg.dataset.dir, cfg.batch_size, 32, net_dataidx_map[client_id]
    )

    trainloaders = {client_id: train_dl}
    testloaders = {client_id: test_dl}

    client_fn = client.gen_client_fn(
        trainloaders=trainloaders,
        testloaders=testloaders,
        cfg=cfg,
    )

    target_device = cfg.get("device", "cpu")
    print(f"[*] Target device configured in YAML: {target_device}")
    print(f"[*] PyTorch report - Is CUDA physically available to this container?: {torch.cuda.is_available()}")

    flower_client = client_fn(str(client_id))
    server_ip = cfg.get("server_ip", "127.0.0.1") 
    server_address = f"{server_ip}:8080"

    max_retries = 30
    retry_delay = 5

    for attempt in range(1, max_retries + 1):
        try:
            standard_client = fl.client.to_client(flower_client)
            fl.client.start_client(
                server_address=server_address,
                client=standard_client
            )
            # If start_client completes successfully, break out of the loop
            break
        except Exception as e:
            print(f"[!] Connection attempt {attempt}/{max_retries} failed.")
            print(f"    Reason: {e}")

            if attempt < max_retries:
                print(f"    Waiting {retry_delay} seconds before retrying...")
                time.sleep(retry_delay)
            else:
                print("[X] Maximum retries reached. Exiting with error.")
                raise e

if __name__ == "__main__":
    main()
