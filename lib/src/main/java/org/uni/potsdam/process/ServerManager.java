package org.uni.potsdam.process;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.TimeUnit;

import org.apache.jena.query.Query;
import org.apache.jena.query.QueryFactory;
import org.uni.potsdam.adapters.gRPC.FleetMethodHub;
import org.uni.potsdam.components.Server;

import static org.uni.potsdam.connector.Connectable.TIMEOUT_SECONDS;

public class ServerManager extends AbstractProcessManager{

  String flowerHostname = "localhost";
  String projectDir = ".";
  ProcessBuilder superlinkCommand = new ProcessBuilder("flower-superlink","--insecure");
  ProcessBuilder runCommand = new ProcessBuilder(
    "flwr", "run",projectDir,"remote-deployment","--stream"
  );
  int gRPCPort = 9092;
  Query query;

  public ServerManager(String hostRBMQ,int portRBMQ,String pathToModel,ProcessBuilder pb){
    this(hostRBMQ, portRBMQ , pathToModel);
    if(pb != null) {
      superlinkCommand = pb;
    }
  }

  public ServerManager(String hostRBMQ,int portRBMQ,String pathToQuery) {
    this.hostRBMQ = hostRBMQ;
    this.portRBMQ = portRBMQ;
    query = QueryFactory.read(pathToQuery);
  }
  
  @Override
  protected Server getComponent() {
    return new Server(hostRBMQ, portRBMQ,query);
  }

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

  public class ServerProcessBundle extends ProcessBundle {
    FleetMethodHub gRPCClient;
    Server server;

    public ServerProcessBundle(Server server,String flowerHostname,int gRPCPort,ProcessBuilder pb) {
      super(pb);
      gRPCClient = new FleetMethodHub(flowerHostname,gRPCPort,server);
      this.server = server;
    }

    @Override
    public CompletableFuture<?> init(CompletableFuture<Integer> procFuture,
      CompletableFuture<Void> componentThread) throws IOException {
      waitForPort(flowerHostname,gRPCPort,30);
      CompletableFuture<Void> gRPCClientRun = CompletableFuture.runAsync(gRPCClient);
      runCommand.redirectErrorStream(true);
      var runProcess = runCommand.start();
      CompletableFuture<Void> runFuture = runProcess.onExit()
      .thenApply(p -> {
        if(p.exitValue() == 0) {
          log.info("Flower Run was Successful");
          server.close();
        } else {
          log.error("Flower Run Failed : "+p.exitValue());
          close();
        }
        return null;
      });

      CompletableFuture<Void> loggingFuture = CompletableFuture.runAsync(() -> {
        try (BufferedReader reader = new BufferedReader(
          new InputStreamReader(runProcess.getInputStream()))) {
            String line;
            while ((line = reader.readLine()) != null) {
              log.info(line);
            }
        } catch (IOException e) {
          log.info("Flower logging stream closed");
        }
      });

      gRPCClientRun.handle((result,ex) -> {
        loggingFuture.cancel(true);
        runFuture.cancel(true);
        if (ex != null) {
          throw new CompletionException(ex);
        }
        return result;
      });

      return CompletableFuture.anyOf(procFuture,componentThread,gRPCClientRun);
    }

    @Override
    public void close() {
      super.close();
      gRPCClient.close();
    }
  }
}
