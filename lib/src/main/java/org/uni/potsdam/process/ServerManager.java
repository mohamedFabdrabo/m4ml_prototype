package org.uni.potsdam.process;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import org.apache.jena.query.Query;
import org.apache.jena.query.QueryFactory;
import org.uni.potsdam.adapters.gRPC.FleetMethodHub;
import org.uni.potsdam.components.Server;

import static org.uni.potsdam.connector.Connectable.TIMEOUT_SECONDS;

/** Manages the server component and its Flower SuperLink process. */
public class ServerManager extends AbstractProcessManager{

  String flowerHostname = "localhost";
  String projectDir = ".";
  ProcessBuilder superlinkCommand = new ProcessBuilder("flower-superlink","--insecure");
  ProcessBuilder runCommand = new ProcessBuilder(
    "flwr", "run",projectDir,"remote-deployment","--stream"
  );
  int gRPCPort = 9092;
  Query query;

  /**
    * Creates a server manager, optionally using a custom SuperLink command.
    *
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param pathToModel path to the SPARQL query file
   * @param pb optional command used to launch the Flower SuperLink
   */
  public ServerManager(String hostRBMQ,int portRBMQ,String pathToModel,ProcessBuilder pb){
    this(hostRBMQ, portRBMQ , pathToModel);
    if(pb != null) {
      superlinkCommand = pb;
    }
  }

  /**
   * Creates a manager using the default Flower SuperLink command.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param pathToQuery path to the SPARQL query file
   */
  public ServerManager(String hostRBMQ,int portRBMQ,String pathToQuery) {
    this.hostRBMQ = hostRBMQ;
    this.portRBMQ = portRBMQ;
    long started = System.nanoTime();
    query = QueryFactory.read(pathToQuery);
    log.info("[M4ML_TIMING] component=superlink operation=query_load duration_ns={}",
        System.nanoTime() - started);
  }
  
  /** Creates the server component managed by this instance. */
  @Override
  protected Server getComponent() {
    return new Server(hostRBMQ, portRBMQ,query);
  }

  /** Waits until a TCP port accepts connections or the timeout elapses. */
  private void waitForPort(String host, int port, int timeoutSeconds) throws IOException {
    long limit = System.currentTimeMillis() + (timeoutSeconds * 1000L);
    while (System.currentTimeMillis() < limit) {
      try (java.net.Socket s = new java.net.Socket()) {
        s.connect(new java.net.InetSocketAddress(host, port), 500);
        return;
      } catch (IOException e) {
        try { Thread.sleep(500); } catch (InterruptedException ie) { Thread.currentThread().interrupt(); }
      }
    }
    throw new IOException("Timeout: Superlink not available on port " + port + " after " + timeoutSeconds + "s");
  }

  /** Waits for a client request and starts Flower server processes when resources permit. */
  @Override
  public void handleIdle() throws InterruptedException {
    var server = (Server) activeComponent;
    var firstRequest = server.forwardQueue.poll(TIMEOUT_SECONDS,TimeUnit.SECONDS);
    if(firstRequest != null) {
      if(isEnvironmentSuitable()) {
        var newBundle = new ServerProcessBundle(server, flowerHostname, gRPCPort, superlinkCommand);
        if(server.attachBundle(newBundle)) {
          server.forwardQueue.add(firstRequest);
          return;
        } 
        log.warn("Did not attach Bundle");
        newBundle.close();
      } 
      server.forwardQueue.add(firstRequest);
      log.warn("Environment Not Suitable");
      Thread.sleep(TIMEOUT_SECONDS);
    }
  }

  /** Process bundle that couples the Flower SuperLink with its gRPC client. */
  public class ServerProcessBundle extends ProcessBundle {
    FleetMethodHub gRPCClient;
    Server server;
    private Process runProcess;
    private CompletableFuture<Void> runLoggingFuture;

    /**
     * Creates a server process bundle.
     * @param server component receiving messages from the gRPC client
     * @param flowerHostname hostname of the Flower SuperLink
     * @param gRPCPort port of the Flower gRPC service
     * @param pb command used to launch the SuperLink
     */
    public ServerProcessBundle(Server server,String flowerHostname,int gRPCPort,ProcessBuilder pb) {
      super(pb);
      gRPCClient = new FleetMethodHub(flowerHostname,gRPCPort,server);
      this.server = server;
    }

    /** Starts the gRPC client and Flower run process, then tracks their completion. */
    @Override
    public CompletableFuture<?> init(CompletableFuture<Integer> procFuture,
      CompletableFuture<Void> componentThread) throws IOException {
      waitForPort(flowerHostname,gRPCPort,30);
      CompletableFuture<Void> gRPCClientRun = CompletableFuture.runAsync(gRPCClient);
      runCommand.redirectErrorStream(true);
      runProcess = runCommand.start();
      log.info("Started Flower run CLI (pid={})", runProcess.pid());
      logFlowerOutput("[M4ML] Flower run CLI started (pid=" + runProcess.pid() + ")");

      runLoggingFuture = CompletableFuture.runAsync(() -> {
        try (BufferedReader reader = new BufferedReader(
          new InputStreamReader(runProcess.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
              logFlowerOutput(line);
            }
        } catch (IOException e) {
          log.error("Failed while reading Flower run output", e);
        }
      });

      CompletableFuture<Void> runFuture = runProcess.onExit()
      .thenCompose(process -> runLoggingFuture.thenRun(() -> {
        int exitCode = process.exitValue();
        String exitMessage = "[M4ML] Flower run CLI exited with code " + exitCode
            + "; CLI exit status alone does not confirm all configured rounds completed.";
        logFlowerOutput(exitMessage);
        if (exitCode == 0) {
          log.info("Flower run CLI exited with code 0; this does not confirm all rounds completed");
          server.close();
        } else {
          log.error("Flower run CLI exited with code {}", exitCode);
          close();
        }
      }));

      gRPCClientRun.whenComplete((result,ex) -> {
        runFuture.cancel(true);
        if (ex != null) {
          log.error("Flower Fleet gRPC client terminated exceptionally", ex);
        }
      });

      return CompletableFuture.anyOf(procFuture,componentThread,gRPCClientRun);
    }

    /** Stops the external processes and closes the gRPC client. */
    @Override
    public void close() {
      stopRunProcess();
      awaitRunOutput();
      super.close();
      gRPCClient.close();
    }

    private void stopRunProcess() {
      Process process = runProcess;
      if (process == null || !process.isAlive()) {
        return;
      }

      log.info("Requesting graceful stop of Flower run CLI (pid={})", process.pid());
      process.destroy();
      try {
        if (!process.waitFor(5, TimeUnit.SECONDS)) {
          log.warn("Flower run CLI did not stop within 5 seconds; forcing termination (pid={})",
              process.pid());
          process.destroyForcibly();
          if (!process.waitFor(5, TimeUnit.SECONDS)) {
            log.error("Flower run CLI remains alive after forced termination (pid={})",
                process.pid());
          }
        }
      } catch (InterruptedException e) {
        process.destroyForcibly();
        Thread.currentThread().interrupt();
        log.warn("Interrupted while stopping Flower run CLI (pid={})", process.pid(), e);
      }
    }

    private void awaitRunOutput() {
      CompletableFuture<Void> loggingFuture = runLoggingFuture;
      if (loggingFuture == null) {
        return;
      }

      try {
        loggingFuture.get(5, TimeUnit.SECONDS);
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        log.warn("Interrupted while waiting for Flower run output logging to finish", e);
      } catch (ExecutionException e) {
        log.error("Flower run output logging terminated exceptionally", e.getCause());
      } catch (TimeoutException e) {
        log.warn("Timed out waiting for Flower run output logging to finish", e);
      }
    }
  }
}
