package org.uni.potsdam.process;

import java.io.BufferedReader;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public abstract class ProcessBundle implements Closeable {

  public static final Logger log = LoggerFactory.getLogger(ProcessBundle.class);

  protected Process flowerProcess;
  ProcessBuilder builder;

  public ProcessBundle(ProcessBuilder pb) {
    this.builder = pb;
    pb.redirectErrorStream(true);
    log.debug(pb.command().toString());
  }

  public CompletableFuture<?> attachTo(CompletableFuture<Void> componentThread) {
    try{
      log.info("Starting flower");
      this.flowerProcess = builder.start();

      CompletableFuture<Void> loggingFuture = CompletableFuture.runAsync(() -> {
        try (BufferedReader reader = new BufferedReader(
          new InputStreamReader(flowerProcess.getInputStream()))) {
            String line;
            while ((line = reader.readLine()) != null) {
              log.info(line);
            }
        } catch (IOException e) {
          log.error("Flower logging stream failed");
        }
      });

      CompletableFuture<Integer> procFuture = flowerProcess.onExit()
        .thenApply(Process::exitValue);

      return init(procFuture,componentThread)
        .handle((result,ex) -> {
          log.info("Closing Bundle");
          close(); 
          loggingFuture.cancel(true);
          if (ex != null) {
            throw new CompletionException(ex);
          }
          return result;
        });
    } catch (Exception e) {
      close();
      return CompletableFuture.failedFuture(e);
    }
  }
  public abstract CompletableFuture<?> init(CompletableFuture<Integer> procFuture,
        CompletableFuture<Void> componentThread) throws IOException;

  @Override
  public void close() {
    if (flowerProcess != null && flowerProcess.isAlive()) {
        flowerProcess.destroyForcibly();
    }
  }
}
