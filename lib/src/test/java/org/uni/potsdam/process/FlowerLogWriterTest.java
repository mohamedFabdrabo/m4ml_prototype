package org.uni.potsdam.process;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class FlowerLogWriterTest {

  @TempDir
  Path logDirectory;

  @Test
  void writesFullOutputAndOnlyTrainingEventsToSummary() throws IOException {
    try (FlowerLogWriter writer = new FlowerLogWriter(logDirectory)) {
      writer.write("SuperLink heartbeat received");
      writer.write("INFO: [ROUND 1/20]");
      writer.write("Aggregated MetricRecord: {'train_loss': 0.42}");
    }

    String runtimeLog = Files.readString(logDirectory.resolve("flower-runtime.log"));
    String trainingLog = Files.readString(logDirectory.resolve("training.log"));

    assertTrue(runtimeLog.contains("SuperLink heartbeat received"));
    assertTrue(runtimeLog.contains("[ROUND 1/20]"));
    assertTrue(trainingLog.contains("[ROUND 1/20]"));
    assertTrue(trainingLog.contains("train_loss"));
    assertFalse(trainingLog.contains("SuperLink heartbeat received"));
  }
}
