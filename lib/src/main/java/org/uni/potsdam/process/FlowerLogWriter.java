package org.uni.potsdam.process;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.List;
import java.util.Locale;

/** Persists complete Flower output and a concise training-focused subset. */
final class FlowerLogWriter implements AutoCloseable {

  private static final List<String> TRAINING_MARKERS = List.of(
      "[m4ml]",
      "starting logstream",
      "created run ",
      "successfully started run ",
      "started task ",
      "app dependencies installed",
      "starting fedavg strategy",
      "number of rounds:",
      "initial global evaluation",
      "[round ",
      "configure_train:",
      "aggregate_train:",
      "aggregated metricrecord:",
      "configure_evaluate:",
      "aggregate_evaluate:",
      "global evaluation",
      "run is finished",
      "no heartbeat received",
      "clientapp stopped responding",
      "received error",
      "failed",
      "failure",
      "killed",
      "stopped",
      "terminated",
      "exception",
      "traceback",
      "timed out",
      "timeout",
      "error",
      "warning",
      " error",
      " warning"
  );

  private final BufferedWriter runtimeWriter;
  private final BufferedWriter trainingWriter;

  FlowerLogWriter(Path logDirectory) throws IOException {
    Files.createDirectories(logDirectory);
    BufferedWriter openedRuntimeWriter = open(logDirectory.resolve("flower-runtime.log"));
    try {
      trainingWriter = open(logDirectory.resolve("training.log"));
      runtimeWriter = openedRuntimeWriter;
    } catch (IOException e) {
      openedRuntimeWriter.close();
      throw e;
    }
  }

  synchronized void write(String line) throws IOException {
    String timestampedLine = Instant.now() + " " + line;
    runtimeWriter.write(timestampedLine);
    runtimeWriter.newLine();
    runtimeWriter.flush();

    if (isTrainingLine(line)) {
      trainingWriter.write(timestampedLine);
      trainingWriter.newLine();
      trainingWriter.flush();
    }
  }

  static boolean isTrainingLine(String line) {
    String normalized = line.toLowerCase(Locale.ROOT);
    return TRAINING_MARKERS.stream().anyMatch(normalized::contains);
  }

  private static BufferedWriter open(Path path) throws IOException {
    return Files.newBufferedWriter(
        path,
        StandardCharsets.UTF_8,
        StandardOpenOption.CREATE,
        StandardOpenOption.APPEND
    );
  }

  @Override
  public synchronized void close() throws IOException {
    try {
      runtimeWriter.close();
    } finally {
      trainingWriter.close();
    }
  }
}
