package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;

import org.uni.potsdam.types.Message;

public abstract class VolatileConnector extends Connector {

  public String queueName;
  public VolatileConnector(String hostRBMQ,int port,ArrayBlockingQueue<Message> queue) {
    super(hostRBMQ,port,queue);
  }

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

  @Override
  public boolean publish(Message message) {
    return super.publish(message.withId(queueName));
  }

  @Override
  void finish() throws IOException {
    log.debug("VOLATILE CLOSING");
    if(queueName != null) {
      inChannel.queueDelete(queueName , false ,false);
    }
  }
}
