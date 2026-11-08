"""quickstart-docker: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from quickstart_docker.task import Net, load_data, load_train_data, load_eval_data
from quickstart_docker.task import test as test_fn
from quickstart_docker.task import train as train_fn

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Load the model and initialize it with the received weights
    state_dict = msg.content["arrays"].to_torch_state_dict()
    model = Net(
        num_classes=state_dict["fc2.weight"].shape[0],
        in_channels=state_dict["conv1.weight"].shape[1],
    )
    model.load_state_dict(state_dict)
    if(torch.cuda.is_available()):
        device = torch.device("cuda:0")
    else:
        exit(1)
    model.to(device)
    trainloader = load_train_data()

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
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Load the model and initialize it with the received weights
    state_dict = msg.content["arrays"].to_torch_state_dict()
    model = Net(
        num_classes=state_dict["fc2.weight"].shape[0],
        in_channels=state_dict["conv1.weight"].shape[1],
    )
    model.load_state_dict(state_dict)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    valloader = load_eval_data()

    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        valloader,
        device,
    )

    # Construct and return reply Message
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
