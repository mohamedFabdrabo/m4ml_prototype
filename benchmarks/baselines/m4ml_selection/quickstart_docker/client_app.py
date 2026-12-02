"""quickstart-docker: A Flower / PyTorch app."""

import sys
import time
import traceback

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from quickstart_docker.task import Net, load_data, load_train_data, load_eval_data, seed_client, partition_fingerprint
from quickstart_docker.task import test as test_fn
from quickstart_docker.task import train as train_fn

# Flower ClientApp
app = ClientApp()

@app.query("identify")
def identify(msg: Message, context: Context) -> Message:
    """Identify the mounted partition without relying on Flower node ordering."""
    fingerprint = partition_fingerprint("partition_train")
    return Message(RecordDict({"identity": ConfigRecord({"fingerprint": fingerprint})}), reply_to=msg)


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    task_started = time.monotonic()
    print("[M4ML] Client train task started", flush=True)
    try:
        seed_client(context.run_config["seed"], msg.content["config"]["server-round"])
        # Load the model and initialize it with the received weights
        state_dict = msg.content["arrays"].to_torch_state_dict()
        model = Net(
            num_classes=state_dict["fc2.weight"].shape[0],
            in_channels=state_dict["conv1.weight"].shape[1],
        )
        model.load_state_dict(state_dict)
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            print("[M4ML] Client train task failed: CUDA is unavailable", flush=True)
            exit(1)
        print(f"[M4ML] Client train task using device={device}", flush=True)
        model.to(device)
        trainloader = load_train_data(context.run_config["batch_size"])
        print(
            f"[M4ML] Client train data loaded: examples={len(trainloader.dataset)}, "
            f"batches={len(trainloader)}",
            flush=True,
        )

        # Call the training function
        train_loss = train_fn(
            model,
            trainloader,
            context.run_config["local_epochs"],
            msg.content["config"]["lr"],
            device,
            float(msg.content["config"]["proximal_mu"]),
        )

        # Construct and return reply Message
        model_record = ArrayRecord(model.state_dict())
        metrics = {
            "train_loss": train_loss,
            "num-examples": len(trainloader.dataset),
        }
        metric_record = MetricRecord(metrics)
        content = RecordDict({"arrays": model_record, "metrics": metric_record})
        print(
            f"[M4ML] Client train task completed: loss={train_loss}, "
            f"examples={len(trainloader.dataset)}, "
            f"elapsed={time.monotonic() - task_started:.1f}s",
            flush=True,
        )
        return Message(content=content, reply_to=msg)
    except Exception as exc:
        print(f"[M4ML] Client train task failed: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    task_started = time.monotonic()
    print("[M4ML] Client evaluate task started", flush=True)
    try:
        seed_client(context.run_config["seed"], msg.content["config"]["server-round"])
        # Load the model and initialize it with the received weights
        state_dict = msg.content["arrays"].to_torch_state_dict()
        model = Net(
            num_classes=state_dict["fc2.weight"].shape[0],
            in_channels=state_dict["conv1.weight"].shape[1],
        )
        model.load_state_dict(state_dict)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[M4ML] Client evaluate task using device={device}", flush=True)
        model.to(device)

        valloader = load_eval_data(context.run_config["batch_size"])
        print(
            f"[M4ML] Client evaluation data loaded: examples={len(valloader.dataset)}, "
            f"batches={len(valloader)}",
            flush=True,
        )

        # Call the evaluation function
        eval_loss, eval_acc = test_fn(model, valloader, device)

        # Construct and return reply Message
        metrics = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "num-examples": len(valloader.dataset),
        }
        metric_record = MetricRecord(metrics)
        content = RecordDict({"metrics": metric_record})
        print(
            f"[M4ML] Client evaluate task completed: loss={eval_loss}, accuracy={eval_acc}, "
            f"examples={len(valloader.dataset)}, "
            f"elapsed={time.monotonic() - task_started:.1f}s",
            flush=True,
        )
        return Message(content=content, reply_to=msg)
    except Exception as exc:
        print(f"[M4ML] Client evaluate task failed: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise
