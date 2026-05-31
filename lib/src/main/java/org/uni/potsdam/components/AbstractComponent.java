package org.uni.potsdam.components;

import org.uni.potsdam.process.ProcessBundle;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.uni.potsdam.connector.Connector;
import org.uni.potsdam.types.Message;
import java.io.IOException;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Set;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;


public abstract class AbstractComponent implements Runnable, AutoCloseable {

  public static final Logger log = LoggerFactory.getLogger(AbstractComponent.class);

  public enum ComponentStatus {
    CLOSED,    
    IDLE,       
    WORKING
  }

  private final ExecutorService executor = Executors.newSingleThreadExecutor();
  protected final AtomicReference<ProcessBundle> processBundle = new AtomicReference<>(null);
  protected final AtomicReference<CompletableFuture<?>> bundleFuture = new AtomicReference<>(null);
  protected CompletableFuture<Void> currentExecution;

  public String hostRBMQ;
  public int portRBMQ;
  public ArrayBlockingQueue<Message> messageQueue;
  protected final int MAX_CACHE_SIZE = 1000;
  private final Set<String> processedIds = Collections.newSetFromMap(
    new LinkedHashMap<String, Boolean>(MAX_CACHE_SIZE, 0.75f, true) {
      @Override
      protected boolean removeEldestEntry(Map.Entry<String, Boolean> eldest) {
        return size() > MAX_CACHE_SIZE;
      }
    }
  );

  public AbstractComponent(String hostRBMQ,int portRBMQ) {
    this.hostRBMQ = hostRBMQ;
    this.portRBMQ = portRBMQ;
    this.messageQueue = new ArrayBlockingQueue<>(MAX_CACHE_SIZE);
  }

  @Override
  public void run() {
    try( Connector connector = getConnector()) {
      connector.connect();
      while (!Thread.currentThread().isInterrupted()) {
        try {
          Message next = connector.getNextMessage();
          if(next != null) {
            if(isNewMessage(next)) {
              processMessage(next,connector);
            }
            connector.acknowledge(next);
          }
        } catch(InterruptedException e){
          Thread.currentThread().interrupt();
        }
      }
    } catch(IOException e1) {
      throw new RuntimeException(e1);
    }
  }

  private boolean isNewMessage(Message message) {
    return processedIds.add(message.id+message.correlationId);
  }

  protected abstract Connector getConnector() throws IOException;

  protected abstract void processMessage(Message message,Connector connector);

  public CompletableFuture<Void> getNewExecutionHandle() {
    if (executor.isShutdown() || executor.isTerminated()) {
      throw new CompletionException(
          new IllegalStateException("Component is closed and cannot restart execution."));
    }
    if (currentExecution != null && !currentExecution.isDone()) {
      return currentExecution;
    }
    currentExecution = CompletableFuture.runAsync(this, executor);

    return currentExecution;
  }

  public void detachAndClose() {
    ProcessBundle bundle = processBundle.getAndSet(null);
    if (bundle != null) {
      bundle.close();
    }
  }

  public boolean attachBundle(ProcessBundle newBundle) {
    if (processBundle.compareAndSet(null, newBundle)) {
      log.info("Starting new Process Bundle");
      var future = newBundle.attachTo(currentExecution);
      bundleFuture.set(future);

      future.whenComplete((result,ex) -> {
          if (ex != null) {
            log.error(ex.getCause().getMessage());
          }
          processBundle.compareAndSet(newBundle,null);
          bundleFuture.compareAndSet(future, null);
          log.info("Clearing last Process Bundle");
        }
      );
      return true;
    }
    return false;
  }

  public void joinActiveBundle() throws InterruptedException {
    CompletableFuture<?> future = bundleFuture.get();
    if (future != null) {
      future.join();
    }
  }

  @Override
  public void close() {

    detachAndClose();

    if (currentExecution != null) {
      currentExecution.cancel(true);
    }

    executor.shutdown();
    try {
      if (!executor.awaitTermination(5, TimeUnit.SECONDS)) {
        executor.shutdownNow();
      }
    } catch (InterruptedException e) {
      executor.shutdownNow();
      Thread.currentThread().interrupt();
    }
  }

  public ComponentStatus getStatus() {
    if (currentExecution == null || currentExecution.isDone()) {
      return ComponentStatus.CLOSED;
    }

    ProcessBundle bundle = processBundle.get();
    if (bundle == null) {
      return ComponentStatus.IDLE;
    }

    return ComponentStatus.WORKING;
  }

}
