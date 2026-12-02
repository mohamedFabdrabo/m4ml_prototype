package org.uni.potsdam.process;

import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.lang.management.ManagementFactory;
import java.lang.management.OperatingSystemMXBean;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.uni.potsdam.components.AbstractComponent;
import static org.uni.potsdam.connector.Connectable.TIMEOUT_SECONDS;

/** Manages the lifecycle of a component and its associated external process. */
public abstract class AbstractProcessManager implements Runnable {

  /** Logger shared by process managers. */
  public static final Logger log = LoggerFactory.getLogger(AbstractProcessManager.class);

  private static final long MIN_FREE_SYSTEM_RAM_MB = 1024;
  private static final long MIN_JAVA_HEAP_MB = 256;       
  private static final int MIN_CORES = 2;

  /** RabbitMQ broker hostname used by the managed component. */
  protected String hostRBMQ;
  /** RabbitMQ broker port used by the managed component. */
  protected int portRBMQ;
  private volatile boolean running = true;
  /** Component currently managed by this process manager, if any. */
  protected AbstractComponent activeComponent;
  private CompletableFuture<?> componentsHandle;

  /**
   * Creates the component instance managed during the next lifecycle iteration.
   * @return newly created component
   */
  protected abstract AbstractComponent getComponent();
  /**
   * Performs manager-specific work while its component is idle.
   * @throws InterruptedException if the idle operation is interrupted
   */
  protected abstract void handleIdle() throws InterruptedException;

  /** Runs the component lifecycle until stopped or interrupted. */
  @Override
  public void run() {
    while(running && !Thread.currentThread().isInterrupted()) {
      try(
        AbstractComponent component = getComponent()
        ) {
        this.activeComponent = component;
        componentsHandle = component.getNewExecutionHandle();
        while(running && !Thread.currentThread().isInterrupted()) {
          manageLifecycle(component);
        }
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
      } catch(CompletionException ce) {
        log.info("Finishing process manager because its component execution completed", ce);
        return;
      } catch (Exception e) {
        log.error("Component interrupted due to a critical error", e);
        try {
          Thread.sleep(5000); 
        } catch (InterruptedException ie) {
          Thread.currentThread().interrupt();
        }
      } finally {
        activeComponent = null;
        componentsHandle = null;
      } 
    }
  }

  /**
   * Advances a component according to its current lifecycle status.
   * @param component component whose status is checked
   * @throws InterruptedException if lifecycle waiting is interrupted
   */
  protected void manageLifecycle(AbstractComponent component) throws InterruptedException {
    switch(component.getStatus()) {
      case CLOSED -> {
        componentsHandle = component.getNewExecutionHandle();
      }
      case IDLE -> {
        handleIdle();
      }
      case WORKING -> {
        component.joinActiveBundle();
        Thread.sleep(TIMEOUT_SECONDS);
      }
    }
  }

  /** Stops the manager and closes its active component. */
  public void stop() {
    AbstractComponent component = activeComponent;
    log.info("Process manager stop requested (component_status={})",
        component == null ? "none" : component.getStatus());
    this.running = false;
    if (component != null) {
      component.close();
    }
  }


  /**
   * Checks that available memory, Java heap, and processor count meet minimum requirements.
   * @return {@code true} when the environment meets all configured minimums
   */
  public static boolean isEnvironmentSuitable() {

    Runtime runtime = Runtime.getRuntime();
    long maxHeapMb = runtime.maxMemory() / (1024 * 1024);
    int cores = runtime.availableProcessors();

    OperatingSystemMXBean osBean = ManagementFactory.getOperatingSystemMXBean();
    long freeSystemRamMb = ((com.sun.management.OperatingSystemMXBean) osBean).getFreeMemorySize() / (1024 * 1024);

    boolean cpuOk = cores >= MIN_CORES;
    boolean jvmOk = maxHeapMb >= MIN_JAVA_HEAP_MB;
    boolean systemOk = freeSystemRamMb >= MIN_FREE_SYSTEM_RAM_MB;

    log.info("CORES: {}/{} HEAP_MB: {}/{} FREE_RAM: {}/{}",cores,MIN_CORES,maxHeapMb,MIN_JAVA_HEAP_MB, freeSystemRamMb,MIN_FREE_SYSTEM_RAM_MB);
    return cpuOk && jvmOk && systemOk;
  }

}
