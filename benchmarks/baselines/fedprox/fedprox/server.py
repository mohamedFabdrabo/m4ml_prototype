"""server.py: Unified logging and metrics file extraction server."""

import json
import os
import pickle
from logging import INFO
from pathlib import Path
from secrets import token_hex

from easydict import EasyDict
from flwr.common import log
from flwr.server import Server
from flwr.server.history import History

SAVE_PATH = Path(os.path.abspath(__file__)).parent.parent / "results"


class ResultsSaverServer(Server):
    """Server to save history to disk."""

    def __init__(
        self,
        *,
        client_manager,
        strategy=None,
        results_saver_fn=None,
        run_config=None,
    ):
        super().__init__(client_manager=client_manager, strategy=strategy)
        self.results_saver_fn = results_saver_fn
        self.run_config = run_config

    def fit(self, num_rounds, timeout):
        """Run federated averaging for a number of rounds."""
        history, elapsed = super().fit(num_rounds, timeout)
        if self.results_saver_fn:
            log(INFO, "Results saver function provided. Executing")
            self.results_saver_fn(history, self.run_config)
        return history, elapsed


def history_saver(history: History, run_config: EasyDict):
    """Save the history from the run to the results directory dynamically."""
    log(INFO, "Saving metrics history to persistent storage...")

    # --- DEFENSIVE CONFIG EXTRACTION ---
    # Safely handle keys that might be missing in FedBN configurations
    dataset_cfg = run_config.get("dataset", {})
    algo_cfg = run_config.get("algorithm", {})

    # Determine algorithm and dataset paths dynamically
    algorithm_name = algo_cfg.get("name", run_config.get("algorithm-name", "UnknownAlgo"))
    dataset_raw_path = dataset_cfg.get("path", run_config.get("dataset_path", "unknown_dataset"))
    dataset_name = Path(str(dataset_raw_path)).name

    num_clients = algo_cfg.get("num_clients", run_config.get("num-clients", 10))
    batch_size = dataset_cfg.get("batch_size", run_config.get("batch-size", 32))
    local_epochs = algo_cfg.get("local_epochs", run_config.get("local-epochs", 1))
    num_rounds = algo_cfg.get("num_server_rounds", run_config.get("num-server-rounds", 10))
    
    # Conditional defaults for FedProx-specific options
    is_powerlaw = dataset_cfg.get("power_law", False)
    mu_val = algo_cfg.get("mu", 0.0)
    strag_frac = algo_cfg.get("stragglers_fraction", 0.0)

    # --- STRING SUFFIX GENERATION ---
    file_suffix: str = (
        f"{'powerlaw' if is_powerlaw else ''}"
        f"_C={num_clients}"
        f"_B={batch_size}"
        f"_E={local_epochs}"
        f"_R={num_rounds}"
        f"_mu={mu_val}"
        f"_strag={strag_frac}"
    )

    path_file_suffix = Path(str(algorithm_name)) / Path(file_suffix)
    final_output_dir = SAVE_PATH / dataset_name / path_file_suffix

    # Save outputs to disk cleanly
    save_results_as_pickle(history, file_path=final_output_dir)
    save_config_file(run_config, save_path=final_output_dir)


def save_results_as_pickle(
    history: History,
    file_path: str | Path,
    extra_results: dict | None = None,
    default_filename: str = "results.pkl",
) -> None:
    """Save results from simulation to pickle with collision fallback protection."""
    path = Path(file_path)
    path.mkdir(exist_ok=True, parents=True)

    def _add_random_suffix(path_: Path):
        print(f"File `{path_}` exists! ")
        suffix = token_hex(4)
        print(f"New results to be saved with suffix: {suffix}")
        return path_.parent / (path_.stem + "_" + suffix + ".pkl")

    if path.is_dir():
        path = path / default_filename

    if path.is_file():
        path = _add_random_suffix(path)

    print(f"Results will be saved into: {path}")

    data = {"history": history}
    if extra_results is not None:
        data = {**data, **extra_results}

    with open(str(path), "wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def save_config_file(config: dict, save_path: Path):
    """Save the experiment's config file to the relevant directory."""
    save_path = save_path / "config.json"
    if os.path.exists(save_path):
        log(INFO, "Config for this run has already been saved before")
    else:
        with open(save_path, "w", encoding="utf8") as fp:
            json.dump(config, fp, indent=4)
