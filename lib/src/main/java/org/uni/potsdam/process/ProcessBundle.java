package org.uni.potsdam.process;

import java.io.BufferedReader;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Coordinates an external process with asynchronous component work. */
public abstract class ProcessBundle implements Closeable {

  /** Logger shared by process bundles. */
  public static final Logger log = LoggerFactory.getLogger(ProcessBundle.class);

  protected Process flowerProcess;
  private FlowerLogWriter flowerLogWriter;
  private CompletableFuture<Void> flowerLoggingFuture;
  ProcessBuilder builder;

  /**
   * Creates a bundle for the supplied external process command.
   * @param pb builder used to start the process
   */
  public ProcessBundle(ProcessBuilder pb) {
    this.builder = pb;
    pb.redirectErrorStream(true);
    log.debug(pb.command().toString());
  }

  /**
   * Starts the process and coordinates its completion with the component thread.
   * @param componentThread completion handle for the associated component
   * @return a future completed when bundle initialization or an associated task completes
   */
  public CompletableFuture<?> attachTo(CompletableFuture<Void> componentThread) {
    try{
      String logDirectory = System.getenv("M4ML_LOG_DIR");
      if (logDirectory != null && !logDirectory.isBlank()) {
        flowerLogWriter = new FlowerLogWriter(Path.of(logDirectory));
        log.info("Persisting Flower output to {}", Path.of(logDirectory).toAbsolutePath());
      }
      log.info("Starting Flower process: {}", builder.command());
      this.flowerProcess = builder.start();
      log.info("Started Flower process (pid={})", flowerProcess.pid());

      flowerLoggingFuture = CompletableFuture.runAsync(() -> {
        try (BufferedReader reader = new BufferedReader(
          new InputStreamReader(flowerProcess.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
              logFlowerOutput(line);
            }
        } catch (IOException e) {
          log.error("Failed while reading Flower process output", e);
        }
      });

      CompletableFuture<Integer> procFuture = flowerProcess.onExit()
        .thenApply(process -> {
          int exitCode = process.exitValue();
          log.info("Flower process exited (pid={}, exit_code={})", process.pid(), exitCode);
          return exitCode;
        });

      return init(procFuture, componentThread)
        .handle((result,ex) -> {
          if (ex != null) {
            log.error("Flower process bundle completed exceptionally", ex);
          } else {
            log.info("Flower process bundle completed");
          }
          close();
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
  /** Initializes bundle-specific services and returns their completion handle. */
  public abstract CompletableFuture<?> init(CompletableFuture<Integer> procFuture,
        CompletableFuture<Void> componentThread) throws IOException;

  /** Persists all Flower output and sends only training events to console when configured. */
  protected void logFlowerOutput(String line) {
    FlowerLogWriter writer = flowerLogWriter;
    if (writer != null) {
      try {
        writer.write(line);
        if (FlowerLogWriter.isTrainingLine(line)) {
          log.info("Flower: {}", line);
        }
        return;
      } catch (IOException e) {
        log.error("Unable to persist Flower output; continuing with console logging", e);
        flowerLogWriter = null;
        closeFlowerLogWriter(writer);
      }
    }
    log.info("Flower: {}", line);
  }

  private void closeFlowerLogWriter(FlowerLogWriter writer) {
    try {
      writer.close();
    } catch (IOException e) {
      log.error("Unable to close Flower log files", e);
    }
  }

  /** Stops the external process and closes Flower log files after output is drained. */
  @Override
  public void close() {
    Process process = flowerProcess;
    if (process != null && process.isAlive()) {
      log.info("Requesting graceful stop of Flower process (pid={})", process.pid());
      process.destroy();
      try {
        if (!process.waitFor(5, TimeUnit.SECONDS)) {
          log.warn("Flower process did not stop within 5 seconds; forcing termination (pid={})",
              process.pid());
          process.destroyForcibly();
          if (!process.waitFor(5, TimeUnit.SECONDS)) {
            log.error("Flower process remains alive after forced termination (pid={})",
                process.pid());
          }
        }
      } catch (InterruptedException e) {
        process.destroyForcibly();
        Thread.currentThread().interrupt();
        log.warn("Interrupted while stopping Flower process (pid={})", process.pid(), e);
      }
    }

    CompletableFuture<Void> loggingFuture = flowerLoggingFuture;
    if (loggingFuture != null) {
      try {
        loggingFuture.get(5, TimeUnit.SECONDS);
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        log.warn("Interrupted while waiting for Flower output logging to finish", e);
      } catch (ExecutionException e) {
        log.error("Flower output logging terminated exceptionally", e.getCause());
      } catch (TimeoutException e) {
        log.warn("Timed out waiting for Flower output logging to finish", e);
      }
    }

    FlowerLogWriter writer = flowerLogWriter;
    flowerLogWriter = null;
    if (writer != null) {
      closeFlowerLogWriter(writer);
    }
  }
}
