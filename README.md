# M4ML Prototype & Test Scripts - Handover Notes

## 1. Current State of the Code
* The code is distributed across 2 different subprojects:

### App Subproject
* The **app** subproject contains the command-line application logic itself
which is executed by the JVM.

* The app can be created by running **gradle build** and will be available as
  executable alongside its dependencies in `proto/app/install/app`.

* It can be started in the ***Server***, ***Client*** or ***Monitor*** mode,
  examples of usage can be found in `proto/m4ml_test/compose/node_standard.yaml`.

* Defining options for the app are the address and port of the message broker as
  well as the path to the respective SPARQL query or RDF graph used by the
  component.

### Lib Subproject
* The **lib** subproject contains the implementation of the different components
  used in the M4ML system as well a series of functionality tests, used during 
  development.

* Simple functionality tests can be found in `proto/lib/test`. Some of them use
  the testcontainer plugin and usage will depend on the connection to the
  docker daemon.

* To determine which functional tests are executed edit the **test** block in
  `proto/lib/build.gradle`

* The logic of the application revolves around the usage of an
  AbstractProcessManager, there is a respective subclass for each mode
  mentioned above (server, client and monitor).  A process manager handles
  the lifetime of an AbstractComponent, which is also branched for each one
  of the 3 modes. This runnable abstract component actively bridges messages
  between a Connector object, an active thread facing the message broker and
  consuming messages from an exclusive, auto-deleting queue, and a Fleet
  object, a thread providing the gRPC interface facing an internal flower
  process, which is managed by the JVM.

* Top-level processing of messages and RDF graphs happens at the
  AbstractComponent level with the `processMessage` method. Basic message types
  are defined in the MessageType enum class.

* CroissantVocab offers a basic interface with shared Resources and
  Properties defining a shared vocabulary to be used by an automatic RDF model 
  generation component. The CroissantBaker class offers a first implementation
  of such component. Whereas the QueryGenerator offers a similar service for the
  automatic generation of SPARQL queries.

* Currently, Clients and Servers are initialized with the assumption that
  their respective RDF graphs and SPARQL queries are available locally in
  the executing unit running the JVM. Their information is forwarded to the 
  central Monitor component which matches either a query against the accumulated
  global knowledge graph with all client's dataset information seen so far or
  runs an incoming RDF graph against all queries which are not older than a 
  pre-defined time-to-live (TTL) age. Similarly, all clients hold a list of received 
  queries and execute them locally in order-of-arrival, also managing them 
  with a TTL variable. Currently, clients do not distinguish between received
  queries and attempt to participate in the training round, regardless of
  matching correctness.

## 2. Deployment scripts in m4ml\_tests

* Test scripts are present in the `proto/m4ml\_test` directory. Process of
  creating new test containers involve adapting the pytorch dependency version 
  in the corresponding **Dockerfile** for the respective deployment environment.
  A simple container contains only the dependencies necessary to run a simple
  flower and JVM processes in parallel, examples can be found at 
  `proto/m4ml\_test/dockerfiles`

* Additional dependencies and volumes are directly mounted to the containers
  during deployment as shown in the files in `proto/m4ml\_test/compose`.

* Specially mounting the java application's executable and respective rdf
  graphs/queries in the m4ml test scenarios makes the deployment flexible and 
  avoids having to recreate the container entirely. Adapt the volumes
  accordingly depending on the location of the respective files in your
  deployment.

* Mounting the flower application code directly into the container running the
  `flwr run` command also allows for the user to adjust the project's
  configuration before deployment. Baselines are available in
  `proto/m4ml_test/baselines`. In the example deployments the container running
  the superlink also starts a new flower training run. 

* For the basic CIFAR10 example in the quickstart-docker baseline one can use
  the dataset available in `proto/m4ml_test/flower/cifar-10-batches-py/`. The
  whole dataset with both training and test splits is available in the 
  `cifar10_complete.npz` file and can be partitioned with the help of
  `partition.py` or the `part.sh` scripts. The script can also create Docker
  compose files with containers holding the respective mounted partitions.

* Some tests use the **Toxiproxy** container to exchange the messages between 
  components. It can serve both as a simple proxy to measure the total amount
  of bytes exchanged and also to create chaotic environments, where packages
  are dropped out, delayed or split. This container is joined by a
  **Prometheus** container that scrapes **Toxiproxy** for information.
  Configuration files for both can be found in `proto/m4ml_test/resources` and 
  are mounted directly before deployment. Toxics and Proxies are defined in
  .json, examples can be found `proto/m4ml_test/resources/toxic_extra`.
  Currently the example deployments activate all proxies contained in 
  `proto/m4ml_test/resources/toxics`, but this can be adjusted in the 
  respective Docker compose file. See
  `proto/m4ml_test/compose/fedprox_standard.yaml` for reference

* A simple test automation is provided in `proto/m4ml_test/check.sh` it runs a
  predefined amount of simulations of a Docker compose file and stores the
  gpu utilization, the application's superlink logs and the metrics scrapped
  by prometheus to a newly generated directory named as the date of the
  simulation's start. All results can be found in `proto/m4ml_test/results`.
  Examples are available in `proto/m4ml_test/results/examples`.

* Basic scripts to show gpu utilization, message overhead and training
  development can be respectively found in
  `proto/m4ml_test/results/(gpu_usage|message_overhead|print)`.  Extracting the
  .csv files for analysing message overhead has been done with grafana so far,
  the `proto/m4ml_test/results/message_overhead/prometheus` directory contains
  an example on how to deploy grafana so, that it accesses prometheus files
  created by 2 test runs.

## 3. What is Unfinished / Known Hurdles

* **Shared RDF vocabulary:** CroissantVocab has to be adjusted to better
  represent the standards demanded by both Schema.org and CroissantML. The
  current implementation diverges and adapts some concepts of those 
  vocabularies. Additionally new vocabularies for the representation of clients
  resources must be added to expand the capacity of client selection in the 
  monitor.

* **Automatic RDF Graph and SPARQL query generation:** CroissantBaker and 
  QueryGenerator both provide basic methods for the creation of RDF graphs 
  and queries respectively, they must be improved together with 
  CroissantVocab to allow for richer Property and Resource descriptions
  allowing for more complex dataset discovery searches. This should further 
  lead to automatic generation of both in a conversional exchange between 
  the user and an LLM-driven chatbot.

* **Semantic enrichment in the monitor:** Initially provided with the
  SynonymManager class, which measures the semantic similarity of incoming 
  dataset attributes and stores similar terms in groups surrounding a common
  root term (the first term for which no match is found). Instances of this 
  class were used to embed attribute synonyms into incoming SPARQL queries, but
  its usage deemed too problematic and strongly dependant of the SPARQL queries 
  format underneath. A new approach could leverage the semantic capabilities
  of more complex vocabularies like OWL. Leveraging this decision to the monitor
  opens up the possibility of clients unnecessarily receiving job requests unfit
  for their data, requiring therefore a second validity check at the client
  itself.

* **Improvement of Query Handling:** Both Monitor and Clients deal with incoming
  queries in order-of-arrival and do not discriminate their content or prioritise
  selection. Possible improvements include: 
    * **Monitor:** distribution of a server's query request to the clients
    only when the requested amount of clients is reached, live update
    of client's compute resources and new SPARQL request prioritization mechanisms.
    * **Client:** possibility to not connect to the monitor for participation in
    training (privacy-driven), dynamic request prioritization (performance-driven) 
    and new resource monitoring capabilities.

* **Further fault-recovery testing:** Basic recovery scenarios have been tested
  during development, though possible impacts of the auto-recovery mechanism
  provided by RabbitMQ and the Connector component themselves have to be further
  tested in more chaotic scenarios. Specially fine tuning the graceful shutdown
  and recreation of connections in jittery connections. 

* **Fault tolerance with internal flower errors:** Also demanding further
  investigation is the process management involved when dealing with internal
  flower errors. The current implementation is very sensitive when facing
  errors, shutting down and abandoning the training run when dealing with them.

* **Fine-tuning control parameters:** AbstractProcessManager and Connectable
  both contain control parameters decisive for the monitoring of the execution
  resources available to the JVM at runtime and the communication recovery
  attempts when facing network instability. These parameters are now initialized
  with generic values, but further study is required for their optimization.
  Additionally, the gRPC entry-points present in FleetService and FleetHub may
  have to be adjusted to specific use-cases. For example, the standard
  implementation adjusts the maxInboundMessageSize to 16MB to handle model
  updates for the fedProx baseline.

* **Improving Messages:** Implementation of the message class grew bloated
  through development and needs to be refactored. Future decisions regarding the
  types of messages exchanged, their content and their processing in the
  different components should help shape its most content-efficient form.
