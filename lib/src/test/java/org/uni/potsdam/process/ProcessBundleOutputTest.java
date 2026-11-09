package org.uni.potsdam.process;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Test;

class ProcessBundleOutputTest {

  @Test
  void readsBothProcessOutputsWhenCommonPoolIsSaturated() throws Exception {
    int parallelism = ForkJoinPool.getCommonPoolParallelism();
    CountDownLatch workersStarted = new CountDownLatch(parallelism);
    CountDownLatch releaseWorkers = new CountDownLatch(1);
    List<CompletableFuture<Void>> blockers = new ArrayList<>();
    for (int i = 0; i < parallelism; i++) {
      blockers.add(CompletableFuture.runAsync(() -> {
        workersStarted.countDown();
        try {
          releaseWorkers.await();
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
        }
      }));
    }

    CountDownLatch processOutput = new CountDownLatch(1);
    CountDownLatch cliOutput = new CountDownLatch(1);
    ProcessBundle bundle = new ProcessBundle(
        new ProcessBuilder("sh", "-c", "echo test-process-output; exec sleep 20")) {
      @Override
      public CompletableFuture<?> init(CompletableFuture<Integer> process,
          CompletableFuture<Void> component) throws IOException {
        CompletableFuture.runAsync(cliOutput::countDown, FLOWER_OUTPUT_EXECUTOR);
        return component;
      }

      @Override
      protected void onFlowerOutputLine(String line) {
        if (line.contains("test-process-output")) {
          processOutput.countDown();
        }
      }
    };

    try {
      assertTrue(workersStarted.await(5, TimeUnit.SECONDS));
      bundle.attachTo(new CompletableFuture<>());
      assertTrue(processOutput.await(5, TimeUnit.SECONDS), "Flower process reader was blocked");
      assertTrue(cliOutput.await(5, TimeUnit.SECONDS), "Flower CLI reader was blocked");
    } finally {
      releaseWorkers.countDown();
      bundle.close();
      CompletableFuture.allOf(blockers.toArray(CompletableFuture[]::new)).get(5, TimeUnit.SECONDS);
    }
  }
}
