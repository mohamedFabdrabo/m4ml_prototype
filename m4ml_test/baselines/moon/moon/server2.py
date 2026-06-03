import os
import shutil
from pathlib import Path
import flwr as fl
import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from moon import server
from moon.dataset import get_dataloader
from moon.utils import plot_metric_from_history


@hydra.main(config_path="conf", config_name="base", version_base=None)
def main(cfg: DictConfig) -> None:
    # Clean the model directory to save models for MOON
    if cfg.alg == "moon":
        if os.path.exists(cfg.model.dir):
            shutil.rmtree(cfg.model.dir)

    print("--- Starting Server ---")
    print(OmegaConf.to_yaml(cfg))

    # Load Global evaluation dataset
    _, test_global_dl, _, _ = get_dataloader(
        dataset=cfg.dataset.name,
        datadir=cfg.dataset.dir,
        train_bs=cfg.batch_size,
        test_bs=32,
    )

    # Server's device
    device = (
        torch.device("cuda:0")
        if torch.cuda.is_available() and cfg.server_device == "cuda"
        else "cpu"
    )
    evaluate_fn = server.gen_evaluate_fn(test_global_dl, device=device, cfg=cfg)

    # Define strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=cfg.fraction_fit,
        fraction_evaluate=0.0,
        evaluate_fn=evaluate_fn,
    )

    # Start Flower Server (Binding to all interfaces on port 8080)
    # Adjust server_address if you want to use a custom port
    history = fl.server.start_server(
        server_address="0.0.0.0:8080", 
        config=fl.server.ServerConfig(num_rounds=cfg.num_rounds),
        strategy=strategy,
    )

    # Clean up
    if cfg.alg == "moon":
        shutil.rmtree(cfg.model.dir)

    # Save results
    print("................")
    print(history)

    save_path = HydraConfig.get().runtime.output_dir
    strategy_name = strategy.__class__.__name__
    file_suffix: str = (
        f"_{strategy_name}"
        f"{'_dataset' if cfg.dataset.name else ''}"
        f"_C={cfg.num_clients}"
        f"_B={cfg.batch_size}"
        f"_E={cfg.num_epochs}"
        f"_R={cfg.num_rounds}"
        f"_mu={cfg.mu}"
    )

    plot_metric_from_history(history, Path(save_path), file_suffix)


if __name__ == "__main__":
    main()
