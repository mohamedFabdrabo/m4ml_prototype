"""Build and query the server-side RDF graph for client selection."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from math import comb, isfinite
from numbers import Integral
from pathlib import Path
import time

from rdflib import Graph, Literal, Namespace, RDF, URIRef

from quickstart_docker.selection_data import CIFAR100_LABELS


EX = Namespace("https://m4ml.example/selection/")


def build_graph(partitions: Iterable[tuple[str, Sequence[int]]]) -> Graph:
    """Create metadata from (fingerprint, training labels) pairs."""
    graph = Graph()
    graph.bind("ex", EX)
    fingerprints = set()
    totals = Counter()
    for fingerprint, labels in partitions:
        if not fingerprint or fingerprint in fingerprints:
            raise ValueError(f"Missing or duplicate partition fingerprint: {fingerprint!r}")
        fingerprints.add(fingerprint)
        client = EX[f"client/{fingerprint}"]
        graph.add((client, RDF.type, EX.Client))
        graph.add((client, EX.fingerprint, Literal(fingerprint)))
        graph.add((client, EX.participations, Literal(0)))
        counts = Counter(labels)
        if not counts:
            raise ValueError(f"Empty training partition: {fingerprint}")
        for label, count in counts.items():
            if not isinstance(label, Integral) or not 0 <= label < len(CIFAR100_LABELS):
                raise ValueError(f"Invalid CIFAR-100 label: {label}")
            totals[label] += count
            distribution = EX[f"distribution/{fingerprint}/class/{label}"]
            graph.add((client, EX.hasClassDistribution, distribution))
            graph.add((distribution, EX.fineClass, EX[f"class/{label}"]))
            graph.add((distribution, EX["count"], Literal(count)))
    for label, total in totals.items():
        fine_class = EX[f"class/{label}"]
        graph.add((fine_class, RDF.type, EX.FineClass))
        graph.add((fine_class, EX.total, Literal(total)))
    return graph


def select_clients(
    graph: Graph,
    query_path: str | Path,
    fingerprints: Sequence[str],
    count: int,
    *,
    server_round: int,
    errors: Mapping[int, float] | None = None,
) -> list[str]:
    """Match a balanced initial cohort, then use validation-guided SPARQL."""
    if server_round < 1:
        raise ValueError("Server round must be positive")
    candidates = set(fingerprints)
    if len(candidates) != len(fingerprints) or not 0 < count <= len(candidates):
        raise ValueError("Invalid candidate identities or selection count")
    known = {
        str(graph.value(client, EX.fingerprint))
        for client in graph.subjects(RDF.type, EX.Client)
    }
    if candidates != known:
        raise ValueError("Connected client identities do not match RDF training partitions")

    if server_round == 1:
        started = time.monotonic()
        rows = list(graph.query("""
            PREFIX ex: <https://m4ml.example/selection/>
            SELECT ?fingerprint ?class ?samples WHERE {
              ?client a ex:Client ; ex:fingerprint ?fingerprint ;
                      ex:hasClassDistribution ?distribution .
              ?distribution ex:fineClass ?class ; ex:count ?samples .
            }
        """))
        query_elapsed = time.monotonic() - started
        profiles: dict[str, Counter] = {fingerprint: Counter() for fingerprint in fingerprints}
        for row in rows:
            fingerprint = str(row.fingerprint)
            if fingerprint not in profiles or not isinstance(row["class"], URIRef):
                raise ValueError(f"Invalid RDF profile for {fingerprint}")
            samples = int(row.samples)
            if samples <= 0 or row["class"] in profiles[fingerprint]:
                raise ValueError(f"Invalid RDF distribution for {fingerprint}")
            profiles[fingerprint][row["class"]] = samples
        if any(not profile for profile in profiles.values()):
            raise ValueError("Missing RDF client profile")
        totals = sum(profiles.values(), Counter())
        total_samples = sum(totals.values())

        def distance(cohort: tuple[str, ...]) -> float:
            distribution = sum((profiles[client] for client in cohort), Counter())
            cohort_samples = sum(distribution.values())
            return sum(
                abs(distribution[label] / cohort_samples - total / total_samples)
                for label, total in totals.items()
            ) / 2

        selected = min(combinations(sorted(candidates), count), key=distance)
        print(
            f"[M4ML] Initial cohort distribution distance={distance(selected):.6f} "
            f"combinations={comb(len(candidates), count)}",
            flush=True,
        )
        print(
            f"[M4ML_TIMING] component=selection_server operation=sparql_select "
            f"round={server_round} duration_s={query_elapsed:.6f} queries=1",
            flush=True,
        )
        return list(selected)

    fine_classes = {
        int(str(fine_class).rsplit("/", 1)[-1]): fine_class
        for fine_class in graph.subjects(RDF.type, EX.FineClass)
    }
    if errors is None or set(errors) != set(fine_classes):
        raise ValueError("Validation errors must cover all RDF fine classes")
    for label, fine_class in fine_classes.items():
        error = errors[label]
        if not isfinite(error) or not 0 <= error <= 1:
            raise ValueError(f"Invalid validation error for class {label}: {error}")
        graph.set((fine_class, EX.weight, Literal(1.0 + error)))
        graph.set((fine_class, EX.covered, Literal(0.0)))
    for client in graph.subjects(RDF.type, EX.Client):
        graph.remove((client, EX.available, None))
        fingerprint = str(graph.value(client, EX.fingerprint))
        if fingerprint in candidates:
            graph.add((client, EX.available, Literal(True)))
        participations = graph.value(client, EX.participations)
        if not isinstance(participations, Literal) or not 0 <= int(participations) <= server_round - 1:
            raise ValueError(f"Invalid participation count for {fingerprint}")
        graph.set((client, EX.penalty, Literal(1.0 + int(participations) / (server_round - 1))))

    query = Path(query_path).read_text(encoding="utf-8")
    selected = []
    query_elapsed = 0.0
    for _ in range(count):
        started = time.monotonic()
        rows = list(graph.query(query))
        query_elapsed += time.monotonic() - started
        if len(rows) != 1:
            raise RuntimeError(f"SPARQL returned {len(rows)} candidates; expected one")
        fingerprint = str(rows[0].fingerprint)
        if fingerprint not in candidates or fingerprint in selected:
            raise RuntimeError(f"SPARQL returned an invalid candidate: {fingerprint}")
        selected.append(fingerprint)
        client = EX[f"client/{fingerprint}"]
        graph.remove((client, EX.available, None))
        for distribution in graph.objects(client, EX.hasClassDistribution):
            fine_class = graph.value(distribution, EX.fineClass)
            samples = graph.value(distribution, EX["count"])
            if not isinstance(fine_class, URIRef) or not isinstance(samples, Literal):
                raise ValueError(f"Incomplete RDF distribution for {fingerprint}")
            total = graph.value(fine_class, EX.total)
            coverage = graph.value(fine_class, EX.covered)
            if not isinstance(total, Literal) or int(total) <= 0 or not isinstance(coverage, Literal):
                raise ValueError(f"Missing total or coverage for {fine_class}")
            graph.set((fine_class, EX.covered, Literal(float(coverage) + int(samples) / int(total))))
    print(
        f"[M4ML_TIMING] component=selection_server operation=sparql_select "
        f"round={server_round} duration_s={query_elapsed:.6f} queries={count}",
        flush=True,
    )
    return selected
