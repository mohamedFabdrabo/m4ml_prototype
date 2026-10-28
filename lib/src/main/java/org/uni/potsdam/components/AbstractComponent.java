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


/** Base lifecycle and message-processing behavior for M4ML components. */
public abstract class AbstractComponent implements Runnable, AutoCloseable {

  /** Logger shared by component implementations. */
  public static final Logger log = LoggerFactory.getLogger(AbstractComponent.class);

  /** Current lifecycle state of a component. */
  public enum ComponentStatus {
    /** No message-processing execution is active. */
    CLOSED,    
    /** The component is running without an attached process bundle. */
    IDLE,       
    /** The component is running an attached process bundle. */
    WORKING
  }

  private final ExecutorService executor = Executors.newSingleThreadExecutor();
  /** Currently attached process bundle, if any. */
  protected final AtomicReference<ProcessBundle> processBundle = new AtomicReference<>(null);
  /** Completion handle for the attached process bundle, if any. */
  protected final AtomicReference<CompletableFuture<?>> bundleFuture = new AtomicReference<>(null);
  /** Completion handle for this component's message-processing loop. */
  protected CompletableFuture<Void> currentExecution;

  /** RabbitMQ broker hostname. */
  public String hostRBMQ;
  /** RabbitMQ broker port. */
  public int portRBMQ;
  /** Bounded queue of messages received by this component. */
  public ArrayBlockingQueue<Message> messageQueue;
  /** Capacity limit used for message and processed-identifier caches. */
  protected final int MAX_CACHE_SIZE = 1000;
  private final Set<String> processedIds = Collections.newSetFromMap(
    new LinkedHashMap<String, Boolean>(MAX_CACHE_SIZE, 0.75f, true) {
      @Override
      protected boolean removeEldestEntry(Map.Entry<String, Boolean> eldest) {
        return size() > MAX_CACHE_SIZE;
      }
    }
  );

  /**
   * Creates a component connected to the specified RabbitMQ broker.
   * @param hostRBMQ broker hostname
   * @param portRBMQ broker port
   */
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

  /**
   * Creates the broker connector used by this component.
   * @return configured message-broker connector
   * @throws IOException if connector initialization fails
   */
  protected abstract Connector getConnector() throws IOException;

  /**
   * Processes a newly received message.
   * @param message message to process
   * @param connector connector used to acknowledge or publish messages
   */
  protected abstract void processMessage(Message message,Connector connector);

  /**
   * Starts message processing on the component executor, or returns its active handle.
   * @return completion handle for message processing
   * @throws CompletionException if this component has already been closed
   */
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

  /** Detaches and closes the currently attached process bundle, if any. */
  public void detachAndClose() {
    ProcessBundle bundle = processBundle.getAndSet(null);
    if (bundle != null) {
      bundle.close();
    }
  }

  /**
   * Attaches a process bundle if none is currently active.
   * @param newBundle bundle to attach
   * @return {@code true} if attached; otherwise {@code false}
   */
  public boolean attachBundle(ProcessBundle newBundle) {
    if (processBundle.compareAndSet(null, newBundle)) {
      log.info("Starting new Process Bundle");
      var future = newBundle.attachTo(currentExecution);
      bundleFuture.set(future);

      future.whenComplete((result,ex) -> {
          if (ex != null) {
            log.error("Attached process bundle terminated exceptionally", ex);
          } else {
            log.info("Attached process bundle completed");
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

  /**
   * Waits for the active process bundle to finish, if one is attached.
   * @throws InterruptedException if the waiting thread is interrupted
   */
  public void joinActiveBundle() throws InterruptedException {
    CompletableFuture<?> future = bundleFuture.get();
    if (future != null) {
      future.join();
    }
  }

  /** Stops message processing and closes any attached process bundle. */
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

  /**
   * Returns whether the component is closed, idle, or running a process bundle.
   * @return current component lifecycle status
   */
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
