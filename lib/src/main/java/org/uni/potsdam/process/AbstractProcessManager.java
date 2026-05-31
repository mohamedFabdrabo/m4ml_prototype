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

public abstract class AbstractProcessManager implements Runnable {

  public static final Logger log = LoggerFactory.getLogger(AbstractProcessManager.class);

  private static final long MIN_FREE_SYSTEM_RAM_MB = 1024;
  private static final long MIN_JAVA_HEAP_MB = 256;       
  private static final int MIN_CORES = 2;

  protected String hostRBMQ;
  protected int portRBMQ;
  private volatile boolean running = true;
  protected AbstractComponent activeComponent;
  private CompletableFuture<?> componentsHandle;

  protected abstract AbstractComponent getComponent();
  protected abstract void handleIdle() throws InterruptedException;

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
        log.info("Finishing execution");
        return;
      } catch (Exception e) {
        log.error("Component interrupted due to critical error : "+e.getMessage());
        e.printStackTrace();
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

  public void stop() {
    log.debug("Stopping");
    this.running = false;
    if (activeComponent != null) {
      activeComponent.close();
    }
  }


  public static boolean isEnvironmentSuitable() {

    Runtime runtime = Runtime.getRuntime();
    long maxHeapMb = runtime.maxMemory() / (1024 * 1024);
    int cores = runtime.availableProcessors();

    OperatingSystemMXBean osBean = ManagementFactory.getOperatingSystemMXBean();
    long freeSystemRamMb = ((com.sun.management.OperatingSystemMXBean) osBean).getFreeMemorySize() / (1024 * 1024);

    boolean cpuOk = cores >= MIN_CORES;
    boolean jvmOk = maxHeapMb >= MIN_JAVA_HEAP_MB;
    boolean systemOk = freeSystemRamMb >= MIN_FREE_SYSTEM_RAM_MB;

    log.debug("CORES: {}/{} HEAP_MB: {}/{} FREE_RAM: {}/{}",cores,MIN_CORES,maxHeapMb,MIN_JAVA_HEAP_MB, freeSystemRamMb,MIN_FREE_SYSTEM_RAM_MB);
    return cpuOk && jvmOk && systemOk;
  }

}
