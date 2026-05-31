package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.concurrent.ArrayBlockingQueue;

import org.uni.potsdam.rdf.CroissantBaker;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

public class BasicConnector extends VolatileConnector {

  private CroissantBaker baker;

  public BasicConnector(String hostRBMQ,int port, CroissantBaker  model,ArrayBlockingQueue<Message> queue) throws IOException {
    super(hostRBMQ,port,queue);
    this.baker = model;
  }

  @Override
  public void connect() {
    super.connect();
    baker.setIdentifier(queueName);
    tryToExecute(() -> {
      publish(new Message( 
        MessageType.CLIENT_METADATA,
    "monitor.metadata",
        baker.serialize())
        .withId(queueName)
        .withCorrelationId(java.util.UUID.randomUUID().toString()));
    });
  }
  
}
