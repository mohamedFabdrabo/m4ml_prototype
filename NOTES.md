# M4ML Prototype — Onboarding Notes (Matching-Focused)

> Top-down picture of the repo. No deep code details — just what each part is, how it runs,
> and everything relevant to the **query↔dataset matching** work.
> Project untouched; these notes live outside `m4ml_prototype/`.

---

## 1. What this project is

**M4ML** is a federated-learning (FL) middleware built around **Flower**. Its core idea:
before training, FL servers publish a **SPARQL query** describing the data they need, and
clients publish an **RDF graph (Croissant/Schema.org metadata)** describing the data they have.
A central **Monitor** matches queries against client metadata and tells matching clients to join
the training run. Training itself is plain Flower (superlink/supernode) — the middleware wraps it.

Tech stack: **Java 17+/Gradle** middleware, **Apache Jena** (RDF + SPARQL), **RabbitMQ** (messaging),
**gRPC/protobuf** (bridge to Flower processes), **Flower/PyTorch** (actual FL training),
**Docker Compose** (deployment), **LangChain4j MiniLM embeddings** (synonym matching, semi-abandoned).

---

## 2. Architecture (top-down)

```mermaid
graph TB
    subgraph "Server container"
        SFL[flower-superlink<br/>FL orchestrator] <-- gRPC Fleet --> SJ[Java app: server mode<br/>holds query.rq]
    end
    subgraph "Monitor container"
        MON[Java app: monitor mode<br/>★ MATCHING happens here<br/>global Jena Dataset of client graphs]
    end
    subgraph "Client container xN"
        CJ[Java app: client mode<br/>holds model.ttl] <-- gRPC Fleet --> CFL[flower-supernode<br/>trains on local partition]
    end
    RMQ[(RabbitMQ broker)]
    SJ <-- SERVER_QUERY --> RMQ
    RMQ <-- CLIENT_METADATA / SERVER_QUERY --> MON
    RMQ <-- SERVER_QUERY / metadata --> CJ
    SFL <-. Flower FL protocol (train rounds) .-> CFL
```

Two Gradle subprojects:

| Subproject | What it is |
|---|---|
| `app/` | Thin picocli CLI (`org.uni.potsdam.App`) with 3 subcommands: `server`, `client`, `monitor` |
| `lib/` | All the logic. Key packages under `lib/src/main/java/org/uni/potsdam/`: |

Key packages in `lib`:

- **`components/`** — the heart. `AbstractComponent` → `Server`, `Client`, `Monitor` (+ `RDFProcessor`
  base with the query-execution helpers). Each component's `processMessage()` is the top-level logic.
- **`process/`** — `AbstractProcessManager` → `ServerManager`/`ClientManager`/`MonitorManager`:
  lifecycle, spawns & babysits the internal Flower process (`ProcessBuilder`).
- **`connector/`** — RabbitMQ transport threads (`Connector`, `BasicConnector`, `MonitorConnector`, `ServerConnector`).
- **`adapters/gRPC/`** — `FleetMethodHub`, `FleetService`: gRPC bridge Java ↔ local Flower process.
- **`rdf/`** — `CroissantVocab` (shared vocabulary), `CroissantBaker` (auto RDF-graph generation),
  `QueryGenerator` (auto SPARQL generation), `SynonymManager` (embedding-based synonym expansion).
- **`types/`** — `Message`, `MessageType`, `Category`.

`MessageType` values: `CLIENT_METADATA`, `SERVER_QUERY`, `FLOWER_DATA_REQUEST`,
`FLOWER_DATA_RESPONSE`, `HEALTH_CHECK`.

---

## 3. How to run it

### Build
```bash
gradle build          # produces executable at app/install/app (or app/build/install/app)
```

### Full end-to-end run (Docker Compose)
Everything lives in `m4ml_test/`:

1. Partition data once: `./part.sh` → calls `flower/partition.py` (Dirichlet non-IID or IID
   partitions of CIFAR-10/MNIST, writes `partition_{i}/` dirs + distribution plots).
2. `docker compose -f compose/node_standard.yaml up` (or a `cifar/`/`mnist/` variant).
   Containers: **rabbitmq**, **monitor**, **superlink** (server + `flower-superlink`),
   **supernode-N** (clients + `flower-supernode`). Query (`resources/example_query.rq`) and
   client metadata (`resources/test.ttl`) are volume-mounted, as are the Java app, the flower
   baseline code (`baselines/fedprox`, `moon`, `fedbn`, ...) and the data partitions.
3. Automated loop: `check.sh` — runs a compose file N times, saves superlink logs, GPU usage,
   Prometheus metrics into `results/<date>/`. `extract.awk` turns logs into CSV
   (`rounds, loss, accuracy, time`); `results/print/create_diagramm.py` plots them.
4. Optional chaos: Toxiproxy + Prometheus containers (`test.yaml`, `resources/toxics.json`)
   for degraded-network experiments and message-overhead measurement.

### CLI cheat-sheet
```bash
app monitor --rbmq-host=rabbitmq --strictness=0.80 --max-synonyms=10 --ttl=PT30M
app server  --rbmq-host=rabbitmq --query-path=/opt/query.rq  --cmd="flower-superlink --insecure"
app client  --rbmq-host=rabbitmq --model-path=/opt/model.ttl --cmd="flower-supernode --insecure --superlink localhost:9095"
```

---

## 4. What happens at runtime (happy path)

1. Each **client** starts, loads its local `model.ttl` (Croissant metadata about its dataset) and
   sends it as `CLIENT_METADATA` to the Monitor via RabbitMQ.
2. The **server** starts, loads its `query.rq` and sends it as `SERVER_QUERY` to the Monitor.
3. The **Monitor** (★ matching):
   - Stores each client graph as a **named model** in a global Jena `Dataset`
     (`Monitor.clientsResourcesGraph`, one named graph per client ID).
   - On `SERVER_QUERY`: executes the SPARQL query against the **union model** of all client graphs
     → each result binding `?val` is a matched client ID → forwards the query to those clients.
     The query is kept in a `queryQueue` with a TTL.
   - On new `CLIENT_METADATA`: replays all still-alive queued queries against just the new
     client's graph (late-joiner matching).
4. Matched **clients** queue the query and (currently **without re-validating the match**)
   connect their supernode to the training run.
5. The Flower **superlink/supernode** processes do the actual FL rounds; the Java side bridges
   Fleet gRPC calls and monitors process health. Results land in superlink logs → `check.sh`/`extract.awk`.

---

## 5. The matching part (your focus) — file map

| Concern | Where |
|---|---|
| Global graph + match orchestration | `lib/.../components/Monitor.java` (`processMessage`, cases `CLIENT_METADATA` & `SERVER_QUERY`) |
| Query execution primitive | `lib/.../components/RDFProcessor.java` → `applyQuery(QueryInfo, Model)`: Jena `QueryExecutionFactory`, `execSelect()`, collects `?val` bindings |
| Query bookkeeping (TTL, id, arrival) | `QueryInfo` (query + server id + timestamp) in a `queryQueue` |
| Client-side receipt | `lib/.../components/Client.java` (`SERVER_QUERY` case — just queues; no local validation yet) |
| Synonym expansion (semantic matching v0) | `lib/.../rdf/SynonymManager.java` + `RDFProcessor.embedSynonyms()` — MiniLM embeddings rewrite the query's `VALUES` clauses; **currently disabled/commented in Monitor** because it's brittle w.r.t. query shape |
| Metadata generation | `lib/.../rdf/CroissantBaker.java`, vocabulary in `CroissantVocab.java` |
| Query generation | `lib/.../rdf/QueryGenerator.java` |
| Example query / graph | `m4ml_test/resources/example_query.rq` (CIFAR-10-shaped: ≥500 samples, (32,32,3) uint8 image field, label keywords "objects"/"animals"), `m4ml_test/resources/test.ttl` |

**Contract to remember:** a "matching algorithm" here = *given one SPARQL query and a set of
client RDF graphs, return the set of client IDs whose data satisfies the query*. The only hard
API constraint is that the query's SELECT must bind the client identifier as `?val`.

**Known weaknesses (from README + code):** exact-string attribute matching (synonyms disabled),
order-of-arrival query handling with no prioritization, no client-side second validity check,
vocabulary diverges from real Croissant/Schema.org, no notion of client compute resources.

### Existing offline tests you can piggyback on (no containers!)
- `lib/src/test/java/org/uni/potsdam/rdf/RDFTest.java` — pure Jena graph tests.
- `lib/src/test/java/org/uni/potsdam/rdf/SynonymTest.java` — SynonymManager in-memory, no broker.
- `lib/src/test/resources/rdf/` — `test.ttl`, `dataset.ttl`, `big.ttl`, `example_query_5.rq`, Croissant JSON.
- `MonitorTest.java` needs RabbitMQ/testcontainers — the *matching core does not*:
  `applyQuery()` only needs a `Query` + a Jena `Model`. This is the seam for fast evaluation.
- Which tests run is controlled by the `test` block in `lib/build.gradle`.

---

## 6. Brainstorming — how I'd evaluate & develop matching algorithms

### 6.1 Key realization
Matching is **pure and self-contained**: `(SPARQL query, {client graphs}) → {matched client IDs}`.
It needs no RabbitMQ, no gRPC, no Flower, no Docker. So a fast evaluation harness can be a plain
JUnit test / small Java main (or even a JVM-scripted benchmark) that instantiates Jena models
directly and calls the matching function — milliseconds per case instead of minutes per deployment.

### 6.2 Proposed two-tier evaluation

**Tier 1 — Offline matching simulator (run thousands of times, seconds):**
- A harness that loads N synthetic client metadata graphs + M queries, runs a pluggable
  `Matcher` interface, and compares against ground truth.
- Define `interface Matcher { Set<String> match(Query q, Dataset clientGraphs); }`
  - Baseline impl = current behavior (`getUnionModel()` + `applyQuery`).
  - Variants: synonym-expanded queries (re-enable `SynonymManager`), embedding similarity over
    graph attributes, relaxed/partial matching with scoring, OWL/reasoner-backed matching,
    query rewriting, top-k ranking instead of boolean match.
- **Ground truth generation**: generate client graphs programmatically (reuse `CroissantBaker` /
  `partition.py` stats) with controlled perturbations — synonym renames ("label"→"class"),
  missing fields, wrong dtypes, sample-size variations, vocabulary drift. Since I generate the
  perturbation, I know which clients *should* match → labels for free.
- **Metrics**: precision / recall / F1 per query; ranking metrics (P@k, MRR) for scoring matchers;
  matching latency & memory vs. #clients (scalability curve, e.g. 10→10k graphs);
  robustness curves vs. perturbation strength (like the Dirichlet-α axis used in the FL benchmarks).
- Implementation options (decide later):
  a) JUnit tests in `lib/src/test` (fits existing infra, gradle-run);
  b) a separate `matchbench/` Gradle subproject (keeps prototype clean);
  c) Python harness with `rdflib` mirroring the Jena semantics (faster iteration, but risks
     semantic divergence from Jena — probably avoid, Jena is the source of truth).

**Tier 2 — Full end-to-end run (occasional validation):**
- Keep using `check.sh` + a compose file per matcher variant. End-to-end effect of matching =
  which clients participate → affects convergence/accuracy of the FL run.
- Metrics already available: rounds-to-accuracy, final accuracy, wall time (extract.awk CSVs),
  message overhead (Toxiproxy/Prometheus).
- FL-benchmark angle: use `partition.py`'s Dirichlet α to create heterogeneous clients, write
  per-partition `.ttl` files that truthfully describe each partition (sample size, class presence),
  then check that better matching → better client selection → better convergence than
  match-everyone (current behavior effectively includes false-positive clients).

### 6.3 Open questions to resolve
- [ ] Does `applyQuery` on the union model attribute matches to the *right* client, or can
      cross-graph joins produce spurious matches? (union model merges triples — check blank-node
      isolation; matching per-named-graph might be more correct → itself a candidate "algorithm").
- [ ] Where exactly is the seam to plug in a new matcher? Likely refactor `Monitor` to accept a
      `Matcher` strategy — later, when code changes are allowed.
- [ ] How realistic are the generated Croissant graphs vs. real HuggingFace Croissant exports?
      Could scrape real Croissant JSON-LD from HF Hub as a benchmark corpus.
- [ ] Do I need the synonym/semantic axis inside the query (rewrite) or inside the matcher
      (graph-side canonicalization)? Benchmark both.
- [ ] TTL/ordering effects (late-arriving clients) — simulate arrival order in Tier 1 too?
- [ ] What's the target scale (#clients, graph size)? Determines whether union-model scans are viable.

### 6.4 Likely first steps (when I start changing things)
1. Write the Tier-1 harness skeleton + baseline `Matcher` wrapping current `applyQuery` logic.
2. Build the synthetic corpus generator with perturbation knobs + ground truth.
3. Reproduce current behavior's precision/recall as the baseline number.
4. Re-enable & benchmark `SynonymManager` variant; then explore ranking/scoring matchers.
5. Pick winner(s) → validate with 1–2 full compose runs per winner.

---

## 7. Learning roadmap — top-down, choose your depth

```mermaid
graph TD
    L0["LEVEL 0 — The Idea (15 min)<br/>─────────────<br/>M4ML = FL middleware: servers describe data they NEED (SPARQL query),<br/>clients describe data they HAVE (RDF/Croissant graph),<br/>a Monitor MATCHES them → matched clients join Flower training.<br/>📖 NOTES.md §1 + README §1"]

    L1["LEVEL 1 — The Workflow (30 min)<br/>─────────────<br/>client sends CLIENT_METADATA ──► Monitor stores graph<br/>server sends SERVER_QUERY ──► Monitor matches ──► forwards query to matched clients<br/>──► clients join ──► Flower trains (rounds, non-IID partitions)<br/>📖 NOTES.md §2 diagram + §4 happy path"]

    L2["LEVEL 2 — Monitor from the Outside (30 min)<br/>─────────────<br/>Inputs: TTL graphs + .rq queries | Output: matched client IDs (?val)<br/>State: Jena Dataset (one named graph per client) + queryQueue with TTL<br/>Two triggers: new query → match vs union of all graphs;<br/>new client → replay queued queries vs its graph<br/>📖 example_query.rq vs test.ttl side by side"]

    L3["LEVEL 3 — Matching Internals (1–2 h) ★ your work lives here<br/>─────────────<br/>Monitor.processMessage(): both switch cases<br/>RDFProcessor.applyQuery(): QueryExecutionFactory → execSelect → ?val<br/>getUnionModel() semantics (blank nodes, cross-graph joins?)<br/>SynonymManager + embedSynonyms(): the disabled semantic axis<br/>Prereq picked up here: SPARQL + 5 Jena classes, hands-on"]

    L4["LEVEL 4 — Periphery, on demand only<br/>─────────────<br/>Connectors/RabbitMQ · ProcessManagers · gRPC Fleet bridge<br/>CroissantBaker/QueryGenerator · compose files · check.sh · Toxiproxy"]

    L0 --> L1 --> L2 --> L3 --> L4

    STOP1{{"Enough to discuss the project with anyone → stop after L1"}}
    STOP2{{"Enough to design the benchmark harness → stop after L2"}}
    STOP3{{"Enough to write new matching algorithms → stop after L3"}}
    L1 -.-> STOP1
    L2 -.-> STOP2
    L3 -.-> STOP3
```

Depth-decision rule of thumb:

| I want to... | Go to depth |
|---|---|
| Explain the project / talk to the team | **L0–L1** |
| Design the evaluation harness & metrics (matching as black box: query + graphs in, IDs out) | **L2** — the whole Tier-1 simulator can be built knowing only this contract |
| Implement/modify matching algorithms | **L3** — the only level requiring real study (SPARQL + Jena) |
| Debug deployments, message loss, Flower crashes | **L4**, only when it breaks |

Useful asymmetry: **benchmarking only needs L2**, **algorithm development needs L3** →
start building the evaluation harness right after L2 and descend into L3 in parallel.

### Core study list (condensed, ~4 h total)
1. **SPARQL SELECT** (~1–2 h): graph patterns, `FILTER`, `VALUES`, property paths — hands-on by
   dissecting `example_query.rq` against `test.ttl` (Turtle absorbed for free).
2. **Jena in 5 classes** (~1 h): `Model`, `Dataset`/named graphs + `getUnionModel()`,
   `QueryFactory`, `QueryExecution`, `RDFDataMgr` — read `applyQuery()` + `Monitor.processMessage()`,
   then write a 20-line main that runs the example query on test.ttl.
3. **Croissant shape** (~30 min): `Dataset → RecordSet → Field (name, dataType, sampleSize)` —
   all visible in test.ttl; spec only as reference.
4. **FL mental model** (~1 h): rounds, client selection, non-IID/Dirichlet partitions,
   superlink vs supernode; skip baseline internals.

Everything else (Docker, RabbitMQ, gRPC, embeddings, metrics) → on demand.
