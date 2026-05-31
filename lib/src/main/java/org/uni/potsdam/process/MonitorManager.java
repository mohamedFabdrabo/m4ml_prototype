package org.uni.potsdam.process;

import java.time.Duration;
import org.uni.potsdam.components.Monitor;

public class MonitorManager extends AbstractProcessManager{

  Duration maxTTL;
  double strictness;
  int minSynonyms;

  public MonitorManager(String hostRBMQ,int portRBMQ,double synonymStrictness,int minSynonyms,Duration maxTTL){
    this.hostRBMQ = hostRBMQ;
    this.portRBMQ = portRBMQ;
    this.maxTTL = maxTTL;
    this.strictness = synonymStrictness;
    this.minSynonyms = minSynonyms;
  }
  
  @Override
  protected Monitor getComponent() {
    return new Monitor(hostRBMQ,portRBMQ,strictness,minSynonyms,maxTTL);
  }

  @Override
  public void handleIdle() throws InterruptedException { }

}
 
