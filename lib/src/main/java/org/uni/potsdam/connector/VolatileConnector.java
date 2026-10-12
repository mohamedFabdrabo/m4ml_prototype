package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;

import org.uni.potsdam.types.Message;

/** Connector that creates an exclusive, temporary queue for its component. */
public abstract class VolatileConnector extends Connector {

  /** Name of the temporary broker queue created during connection. */
  public String queueName;
  /**
   * Creates a volatile connector.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param port broker port
   * @param queue queue receiving messages
   */
  public VolatileConnector(String hostRBMQ,int port,ArrayBlockingQueue<Message> queue) {
    super(hostRBMQ,port,queue);
  }

  /** Declares a temporary queue, binds it to the exchange, and begins consuming. */
  @Override
  public void connect() {
    super.connect();
    tryToExecute(() -> {
      try(
          var disposableChannel = outConnection.createChannel()
        ) {
        disposableChannel.exchangeDeclarePassive(MAIN_EXCHANGE);
      } 

      queueName = inChannel.queueDeclare(
          "",
          false,
          true,
          false,
          Map.of("x-expires",TIMEOUT_MILLIS)
        ).getQueue();

      inChannel.queueBind(
        queueName,
        MAIN_EXCHANGE,
        queueName);

      inChannel.basicConsume(
        queueName,
      false,
        consumer
        );
    });
  }

  /** Routes the message through this connector's temporary queue identity. */
  @Override
  public boolean publish(Message message) {
    return super.publish(message.withId(queueName));
  }

  /** Deletes this connector's temporary queue when it exists. */
  @Override
  void finish() throws IOException {
    log.debug("VOLATILE CLOSING");
    if(queueName != null) {
      inChannel.queueDelete(queueName , false ,false);
    }
  }
}
