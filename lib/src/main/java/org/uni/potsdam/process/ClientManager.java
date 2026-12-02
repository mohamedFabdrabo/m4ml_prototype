package org.uni.potsdam.process;

import java.io.IOException;
import java.io.InputStream;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.TimeUnit;

import org.apache.jena.rdf.model.Model;
import org.apache.jena.rdf.model.ModelFactory;
import org.apache.jena.riot.RDFDataMgr;
import org.uni.potsdam.adapters.gRPC.FleetService;
import org.uni.potsdam.components.Client;
import static org.uni.potsdam.connector.Connectable.TIMEOUT_SECONDS;

import io.grpc.Server;

/** Manages a client component and starts Flower client processes for matching queries. */
public class ClientManager extends AbstractProcessManager{

  int gRPCPort = 9095;
  ProcessBuilder command = new ProcessBuilder("flower-supernode","--insecure","--superlink","localhost:"+gRPCPort);
  Model model;
  Duration maxTTL;
  String modelLang = "TTL";

  /**
    * Creates a manager, optionally using a custom Flower client command.
    *
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param maxTTL maximum lifetime of queries
   * @param pathToModel path to the client's Turtle metadata file
   * @param pb optional command used to launch the Flower client
   */
  public ClientManager(String hostRBMQ,int portRBMQ, Duration maxTTL,String pathToModel,ProcessBuilder pb){
    this(hostRBMQ, portRBMQ, maxTTL, pathToModel);
    if(pb != null) {
      command = pb;
    }
  }

  /**
   * Creates a manager using the default Flower client command.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param maxTTL maximum lifetime of queries
   * @param pathToModel path to the client's Turtle metadata file
   */
  public ClientManager(String hostRBMQ,int portRBMQ, Duration maxTTL,String pathToModel){
    this.hostRBMQ = hostRBMQ;
    this.portRBMQ = portRBMQ;
    this.maxTTL = maxTTL;
    model = ModelFactory.createDefaultModel();

    long started = System.nanoTime();
    InputStream in = RDFDataMgr.open(pathToModel);
    model.read(in,null,modelLang);
    long elapsed = System.nanoTime() - started;
    log.info("[M4ML_TIMING] component=supernode operation=rdf_load duration_ns={} triples={}",
        elapsed, model.size());
  }
  
  /** Creates the client component managed by this instance. */
  @Override
  protected Client getComponent() {
    return new Client(hostRBMQ,portRBMQ,maxTTL,model);
  }

  /** Waits for a matching query and starts a Flower process when resources permit. */
  @Override
  public void handleIdle() throws InterruptedException {
    var client = (Client) activeComponent;
    var nextQuery = client.queryQueue.poll(TIMEOUT_SECONDS,TimeUnit.SECONDS);
    if(nextQuery != null) {
      if(isEnvironmentSuitable()) {
        var newBundle = new ClientProcessBundle(client, gRPCPort, nextQuery.id, command);
        if(client.attachBundle(newBundle)) {
          return;
        } 
        log.warn("Did not attach Bundle");
        newBundle.close();
      }
      client.queryQueue.add(nextQuery);
      log.warn("Environment not Suitable");
      Thread.sleep(TIMEOUT_SECONDS);
    }
  }

  /**
   * Checks whether the configured Python dependencies are available to the checker process.
   * @param deps package names to check
   * @return {@code true} when the checker exits successfully
   * @throws Exception if the checker process cannot be started or awaited
   */
  public boolean hasPythonDeps(List<String> deps) throws Exception {
    List<String> command = new ArrayList<>();
    command.add("python3");
    command.add("checker.py");
    command.addAll(deps);

    ProcessBuilder pb = new ProcessBuilder(command);

    Process process = pb.start();
    int exitCode = process.waitFor();

    return exitCode == 0;
  }


  /** Process bundle that couples a Flower client process with its gRPC service. */
  public class ClientProcessBundle extends ProcessBundle {
    FleetService gRPCStarter;
    Server gRPCServer;

    /**
     * Creates a client process bundle.
     * @param client component served by gRPC
     * @param gRPCPort local port for the gRPC service
     * @param queueID identifier of the server queue
     * @param pb process command to start
     */
    public ClientProcessBundle(Client client,int gRPCPort,String queueID,ProcessBuilder pb) {
      super(pb);
      gRPCStarter = new FleetService(client,queueID);
    }

    /** Starts the gRPC server and completes when the process or component stops. */
    @Override
    public CompletableFuture<?> init(CompletableFuture<Integer> procFuture,
      CompletableFuture<Void> componentThread) {
      gRPCServer = gRPCStarter.createGrpcServerAt(gRPCPort);
      try {
        gRPCServer.start();
      } catch(Exception e){
        return CompletableFuture.completedFuture(e);
      }
      return CompletableFuture.anyOf(procFuture, componentThread);
    }

    /** Stops the Flower process and shuts down the gRPC server. */
    @Override
    public void close() {
      super.close();
      if(gRPCServer != null && !gRPCServer.isTerminated()) {
        gRPCServer.shutdown();
        try {
          if (!gRPCServer.awaitTermination(5, TimeUnit.SECONDS)) {
            gRPCServer.shutdownNow();
          }
        } catch (InterruptedException e) {
          gRPCServer.shutdownNow();
          Thread.currentThread().interrupt();
        }
      }
    }
  }
}
