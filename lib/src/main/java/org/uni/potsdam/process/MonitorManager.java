package org.uni.potsdam.process;

import java.time.Duration;
import org.uni.potsdam.components.Monitor;

/** Manages the monitor component that coordinates clients and servers. */
public class MonitorManager extends AbstractProcessManager{

  Duration maxTTL;
  double strictness;
  int minSynonyms;

  /**
   * Creates a monitor manager with broker and matching configuration.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param synonymStrictness minimum synonym similarity threshold
   * @param minSynonyms maximum number of candidate synonyms
   * @param maxTTL maximum lifetime of registered queries
   */
  public MonitorManager(String hostRBMQ,int portRBMQ,double synonymStrictness,int minSynonyms,Duration maxTTL){
    this.hostRBMQ = hostRBMQ;
    this.portRBMQ = portRBMQ;
    this.maxTTL = maxTTL;
    this.strictness = synonymStrictness;
    this.minSynonyms = minSynonyms;
  }
  
  /** Creates the monitor component managed by this instance. */
  @Override
  protected Monitor getComponent() {
    return new Monitor(hostRBMQ,portRBMQ,strictness,minSynonyms,maxTTL);
  }

  /** Performs no additional work while the monitor is idle. */
  @Override
  public void handleIdle() throws InterruptedException { }

}
 
