"""Flower FedAvg with per-round RDF-based training selection."""

from collections.abc import Iterable
from pathlib import Path
import time

from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg
from flwr.serverapp.strategy.strategy_utils import sample_nodes
from rdflib import Graph, Literal

from quickstart_docker.selection_graph import EX, select_clients


CLIENTS_PER_ROUND = 7


class RDFSelectionFedAvg(FedAvg):
    def __init__(self, *, graph: Graph, query_path: str | Path, **kwargs):
        super().__init__(**kwargs)
        self.graph = graph
        self.query_path = query_path
        self.selected: list[str] = []
        self.validation_errors: dict[int, float] | None = None

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        _, node_ids = sample_nodes(grid, self.min_available_nodes, self.min_available_nodes)
        if len(node_ids) != 10:
            raise RuntimeError(f"Expected exactly 10 Flower nodes, got {len(node_ids)}")
        requests = [
            Message(
                content=RecordDict({"config": ConfigRecord()}),
                message_type="query.identify",
                dst_node_id=node_id,
            )
            for node_id in node_ids
        ]
        started = time.monotonic()
        replies = list(grid.send_and_receive(requests, timeout=120))
        print(
            f"[M4ML_TIMING] component=selection_server operation=identity_roundtrip "
            f"round={server_round} duration_s={time.monotonic() - started:.6f} "
            f"requested={len(requests)} received={len(replies)}",
            flush=True,
        )
        if len(replies) != len(node_ids):
            raise RuntimeError(f"Received {len(replies)}/{len(node_ids)} client identities")
        mapping = {}
        for reply in replies:
            if reply.has_error():
                raise RuntimeError(f"Client identity query failed: {reply.error.reason}")
            node_id = reply.metadata.src_node_id
            fingerprint = reply.content["identity"]["fingerprint"]
            if node_id not in node_ids or fingerprint in mapping:
                raise RuntimeError(f"Invalid or duplicate client identity: {fingerprint}")
            mapping[fingerprint] = node_id
        if set(mapping.values()) != set(node_ids):
            raise RuntimeError("Client identity responses do not match available nodes")
        started = time.monotonic()
        selected = select_clients(
            self.graph, self.query_path, list(mapping), CLIENTS_PER_ROUND,
            server_round=server_round, errors=self.validation_errors,
        )
        self.selected = selected
        print(
            f"[M4ML_TIMING] component=selection_server operation=selection_total "
            f"round={server_round} duration_s={time.monotonic() - started:.6f}",
            flush=True,
        )
        print(
            f"[M4ML] RDF selection round={server_round} "
            f"partitions={selected} nodes={[mapping[key] for key in selected]}",
            flush=True,
        )
        config["server-round"] = server_round
        record = RecordDict({self.arrayrecord_key: arrays, self.configrecord_key: config})
        return self._construct_messages(record, [mapping[key] for key in selected], MessageType.TRAIN)

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies = list(replies)
        if len(replies) != CLIENTS_PER_ROUND or any(reply.has_error() for reply in replies):
            raise RuntimeError(
                f"Round {server_round} did not receive {CLIENTS_PER_ROUND} successful training replies"
            )
        if len(self.selected) != CLIENTS_PER_ROUND:
            raise RuntimeError(f"Round {server_round} has no matching client selection")
        result = super().aggregate_train(server_round, replies)
        for fingerprint in self.selected:
            client = EX[f"client/{fingerprint}"]
            count = self.graph.value(client, EX.participations)
            if not isinstance(count, Literal):
                raise ValueError(f"Missing participation count for {fingerprint}")
            self.graph.set((client, EX.participations, Literal(int(count) + 1)))
        self.selected = []
        return result
