package org.uni.potsdam.components;

import java.io.IOException;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;

import org.apache.jena.query.Query;
import org.uni.potsdam.connector.Connector;
import org.uni.potsdam.connector.ServerConnector;
import org.uni.potsdam.types.Message;

/** Server component that forwards Flower requests to connected client queues. */
public class Server extends AbstractComponent {

  Query query;
  /** Requests waiting to be forwarded to the Flower server process. */
  public ArrayBlockingQueue<Message> forwardQueue;
  private final Set<String> deadClients = Collections.newSetFromMap(
    new LinkedHashMap<String, Boolean>(MAX_CACHE_SIZE, 0.75f, true) {
      @Override
      protected boolean removeEldestEntry(Map.Entry<String, Boolean> eldest) {
        return size() > MAX_CACHE_SIZE;
      }
    }
  );

  /**
   * Creates a server component for the supplied broker and dataset query.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param query SPARQL query used to discover matching clients
   */
  public Server(String hostRBMQ,int portRBMQ,Query query) {
    super(hostRBMQ,portRBMQ);
    this.query = query;
    forwardQueue = new ArrayBlockingQueue<>(MAX_CACHE_SIZE);
  }

  /** Creates the server's RabbitMQ connector and publishes its query. */
  @Override
  protected Connector getConnector() throws IOException {
    return new ServerConnector(hostRBMQ,portRBMQ,query,messageQueue);
  }

  /** Queues Flower requests and publishes their corresponding responses. */
  @Override
  protected void processMessage(Message message,Connector connector) {
    if(!deadClients.contains(message.id)) {
      switch(message.type) {
        case FLOWER_DATA_REQUEST -> {
          forwardQueue.add(message);
        }

        case FLOWER_DATA_RESPONSE -> {
          if(!connector.publish(message)){
            log.error("Failed to publish");
            deadClients.add(message.routingKey);
          }
        }
        default -> {}
      }
    }
  }
  
}
