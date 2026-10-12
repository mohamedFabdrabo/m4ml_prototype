package org.uni.potsdam.connector;

import com.rabbitmq.client.BuiltinExchangeType;
import java.io.IOException;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;

import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

/** RabbitMQ connector that consumes monitor messages and observes deleted queues. */
public class MonitorConnector extends Connector {

  private final String MONITOR_QUEUE_IN = "monitor-QI";

  private final Map<String, Long> deadIDs = Collections.synchronizedMap(
    new LinkedHashMap<String, Long>(101, 0.75f, true) {
      @Override
      protected boolean removeEldestEntry(Map.Entry<String, Long> eldest) {
        return size() > 10000;
      }
    }
  );

  /**
   * Creates a monitor connector.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param port broker port
   * @param queue queue receiving monitor messages
   * @throws IOException if connector setup fails
   */
  public MonitorConnector(String hostRBMQ,int port,ArrayBlockingQueue<Message> queue) throws IOException {
    super(hostRBMQ,port,queue);
  }

  /** Declares monitor queues and subscribes to broker queue-deletion events. */
  @Override
  public void connect() {
    super.connect();
    tryToExecute(() -> {
      try(
          var disposableChannel = outConnection.createChannel()
        ) {
        disposableChannel.exchangeDeclarePassive("amq.rabbitmq.event");
      } 

      String monitorQueue = inChannel.queueDeclare().getQueue();

      inChannel.queueBind(monitorQueue,"amq.rabbitmq.event","queue.deleted");

      inChannel.basicConsume(monitorQueue,true,(consumerTag,delivery) -> {
        var deadQueue = delivery.getProperties().getHeaders().get("name").toString();
        deadIDs.put(deadQueue,System.currentTimeMillis());
      },consumerTag -> {});

      inChannel.queueDeclare(
        MONITOR_QUEUE_IN,
        false, 
        true, 
        false,
        Map.of("x-expires",TIMEOUT_MILLIS)
      );

      outChannel.exchangeDeclare(
        MAIN_EXCHANGE,
        BuiltinExchangeType.TOPIC
      );

      inChannel.queueBind(
        MONITOR_QUEUE_IN,
        MAIN_EXCHANGE,
        "monitor.#");

      inChannel.basicConsume(
        MONITOR_QUEUE_IN,
      false,
        consumer
        );
    });
  }

  /** Publishes a monitor message unless its target queue is known to be deleted. */
  @Override
  public boolean publish(Message message) {
    if(deadIDs.remove(message.id) != null) {
      log.debug("Monitor forgets queue {}",message.id);
      return false;
    } else if(message.type == MessageType.HEALTH_CHECK) {
      return true;
    }
    return super.publish(
      message
      .withCorrelationId(java.util.UUID.randomUUID().toString())
    );
  }

  /** Deletes monitor-owned broker resources. */
  @Override
  void finish() throws IOException {
    var e = new IOException();
    try {
      inChannel.queueDelete(MONITOR_QUEUE_IN , false ,false);
    } catch(Exception e1){
      e.addSuppressed(e1);
    }
    try {
      inChannel.exchangeDelete( MAIN_EXCHANGE ,false);
    } catch(Exception e2){
      e.addSuppressed(e2);
    }
    if(e.getSuppressed().length > 0) {
      throw e;
    }
  }

}
