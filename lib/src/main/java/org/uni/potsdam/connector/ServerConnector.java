package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.concurrent.ArrayBlockingQueue;

import org.apache.jena.query.Query;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

import com.rabbitmq.client.AMQP;

public class ServerConnector extends VolatileConnector {

  private byte[] serverInfo;
  public ServerConnector(String hostRBMQ,int port, Query query,ArrayBlockingQueue<Message> queue) throws IOException {
    super(hostRBMQ,port,queue);
    this.serverInfo = query.serialize().getBytes();
  }

  @Override
  public void connect() {
    super.connect();
    tryToExecute(() -> {
      publish(new Message( 
        MessageType.SERVER_QUERY,
    "monitor.query",
        serverInfo)
        .withId(queueName)
        .withCorrelationId(java.util.UUID.randomUUID().toString()));
    });
  }

}
