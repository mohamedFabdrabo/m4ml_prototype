package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.concurrent.ArrayBlockingQueue;

import org.apache.jena.query.Query;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

import com.rabbitmq.client.AMQP;

/** Volatile server connector that publishes its discovery query after connecting. */
public class ServerConnector extends VolatileConnector {

  private byte[] serverInfo;
  /**
   * Creates a server connector.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param port broker port
   * @param query SPARQL discovery query to publish
   * @param queue queue receiving server messages
   * @throws IOException if connector setup fails
   */
  public ServerConnector(String hostRBMQ,int port, Query query,ArrayBlockingQueue<Message> queue) throws IOException {
    super(hostRBMQ,port,queue);
    long started = System.nanoTime();
    this.serverInfo = query.serialize().getBytes();
    log.info("[M4ML_TIMING] component=superlink operation=query_serialize duration_ns={} bytes={}",
        System.nanoTime() - started, serverInfo.length);
  }

  /** Connects and publishes the server discovery query. */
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
