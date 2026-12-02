"""quickstart-docker: A Flower / PyTorch app."""

import sys
import time
import traceback

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from quickstart_docker.task import Net, load_data, load_train_data, load_eval_data, seed_client
from quickstart_docker.task import test as test_fn
from quickstart_docker.task import log_timing, train as train_fn

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    task_started = time.monotonic()
    task_started_ns = time.monotonic_ns()
    server_round = msg.content["config"]["server-round"]
    client_id = msg.metadata.dst_node_id
    task_succeeded = False
    print("[M4ML] Client train task started", flush=True)
    try:
        seed_client(context.run_config["seed"], server_round)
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
        fit_started_ns = time.monotonic_ns()
        fit_succeeded = False
        try:
            train_loss = train_fn(
                model,
                trainloader,
                context.run_config["local_epochs"],
                msg.content["config"]["lr"],
                device,
                float(msg.content["config"]["proximal_mu"]),
            )
            fit_succeeded = True
        finally:
            log_timing(
                "client",
                "local_fit",
                fit_started_ns,
                round=server_round,
                client_id=client_id,
                examples=len(trainloader.dataset),
                batches=len(trainloader),
                outcome="completed" if fit_succeeded else "error",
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
        reply = Message(content=content, reply_to=msg)
        task_succeeded = True
        return reply
    except Exception as exc:
        print(f"[M4ML] Client train task failed: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        log_timing(
            "client",
            "train_task",
            task_started_ns,
            round=server_round,
            client_id=client_id,
            outcome="completed" if task_succeeded else "error",
        )


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    task_started = time.monotonic()
    task_started_ns = time.monotonic_ns()
    server_round = msg.content["config"]["server-round"]
    client_id = msg.metadata.dst_node_id
    task_succeeded = False
    print("[M4ML] Client evaluate task started", flush=True)
    try:
        seed_client(context.run_config["seed"], server_round)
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
        evaluation_started_ns = time.monotonic_ns()
        evaluation_succeeded = False
        try:
            eval_loss, eval_acc = test_fn(model, valloader, device)
            evaluation_succeeded = True
        finally:
            log_timing(
                "client",
                "local_evaluate",
                evaluation_started_ns,
                round=server_round,
                client_id=client_id,
                examples=len(valloader.dataset),
                batches=len(valloader),
                outcome="completed" if evaluation_succeeded else "error",
            )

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
        reply = Message(content=content, reply_to=msg)
        task_succeeded = True
        return reply
    except Exception as exc:
        print(f"[M4ML] Client evaluate task failed: {exc!r}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise
    finally:
        log_timing(
            "client",
            "evaluate_task",
            task_started_ns,
            round=server_round,
            client_id=client_id,
            outcome="completed" if task_succeeded else "error",
        )
