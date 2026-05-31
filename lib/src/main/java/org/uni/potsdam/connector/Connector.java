package org.uni.potsdam.connector;

import org.uni.potsdam.types.Category;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

import com.rabbitmq.client.*;
import com.rabbitmq.client.Channel;
import com.rabbitmq.client.impl.recovery.AutorecoveringChannel;
import com.rabbitmq.client.impl.recovery.AutorecoveringConnection;

import java.io.*;                         
import java.util.Objects;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;        

public abstract class Connector implements Connectable {
  
  // RabbitMQ
  protected AutorecoveringChannel inChannel;
  protected AutorecoveringChannel outChannel;
  protected AutorecoveringConnection inConnection;
  protected AutorecoveringConnection outConnection;
  private final AtomicLong channelVersion = new AtomicLong();
  private final AtomicBoolean routingFailed = new AtomicBoolean(false);
  private ConnectionFactory factory;

  // Control
  protected ArrayBlockingQueue<Message> messageQueue;
  protected MessageConsumer consumer;

  public Connector(String hostRBMQ,int port,ArrayBlockingQueue<Message> queue) {
    Objects.<String>requireNonNull(hostRBMQ,"RabbitMQ hostname must not be null");

    factory = new ConnectionFactory();
    factory.setHost(hostRBMQ);
    factory.setPort(port);
    factory.setRequestedHeartbeat(TIMEOUT_SECONDS);
    factory.setConnectionTimeout(TIMEOUT_SECONDS);
    factory.setAutomaticRecoveryEnabled(true);
    factory.setTopologyRecoveryEnabled(true);
    factory.setNetworkRecoveryInterval((int)BASE*1000);
    messageQueue = queue;
  }

  public void connect() {
    log.debug("Connecting to Broker");
    tryToExecute(() -> {
      inConnection = (AutorecoveringConnection) factory.newConnection();
      outConnection = (AutorecoveringConnection) factory.newConnection();

      inConnection.addRecoveryListener(new RecoveryListener() {
        @Override
        public void handleRecovery(Recoverable recoverable) {
          channelVersion.incrementAndGet();
        }
        @Override
        public void handleRecoveryStarted(Recoverable recoverable) {
        }
      });

      inChannel = (AutorecoveringChannel) inConnection.createChannel();
      outChannel = (AutorecoveringChannel) outConnection.createChannel();

      outChannel.addRecoveryListener(new RecoveryListener() {
        @Override
        public void handleRecovery(Recoverable recoverable) {
          try {
            ((Channel) recoverable).confirmSelect();
          } catch (IOException e) {
            throw new RuntimeException(e);
          }
        }
        @Override
        public void handleRecoveryStarted(Recoverable recoverable) {
          log.warn("Network disconnect detected. Attempting to recover...");
        }
      });

      outChannel.addReturnListener(returnMessage -> {
        routingFailed.set(true);
        log.warn("Routing Failed");
      });

      outChannel.confirmSelect();

      consumer = new MessageConsumer(inChannel);
    });
  }

  public Message getNextMessage() throws InterruptedException{
    Message msg =  messageQueue.poll(TIMEOUT_SECONDS,TimeUnit.SECONDS);

    if(msg != null) {
      return msg;
    }

    if(inConnection != null && !inConnection.isOpen()) {
      throw new RuntimeException("RabbitMQ Connection dead. Grace period exceeded.");
    }
    return null;
  }

  abstract void finish() throws IOException;

  /**
   * Publishes a message to the RabbitMQ broker.
   * Attaches relevant metadata to the header if available.
   * Confirms reception of the message by the broker and 
   * returns true, if the queue to which it was intended 
   * still exists.  
   */
  public boolean publish(Message message) {
    tryToExecute(() -> {
      var properties = new AMQP.BasicProperties().builder().type(message.type.toString());
      if(message.correlationId != null ) {
        properties.messageId(message.correlationId);
      }
      if(message.id != null ) {
        properties.appId(message.id);
      }
      if(message.category != null ) {
        properties.contentType(message.category.toString());
      }
      log.info("PUBLISH : "+message);

      outChannel.basicPublish(
        MAIN_EXCHANGE,
        message.routingKey,
        true,
        properties.build(),
        message.body
      );
      outChannel.waitForConfirmsOrDie(PUBLISH_TIMEOUT_MILLIS);
    });
    return !routingFailed.getAndSet(false);
  }

  /**
   * Close RabbitMQ connections if they are still open.
   */
  @Override
  public void close() throws IOException {
    var masterException = new IOException();
    try {
      if(inConnection != null && inConnection.isOpen()) {
        finish();
      }
    } catch(IOException e1){
      masterException.addSuppressed(e1);
    }
    for (Connection connection : new Connection[]{inConnection,outConnection}) {
      try {
        if(connection != null) {
          connection.abort();
        }
      } catch(Exception e2){
        masterException.addSuppressed(e2);
      }
    }
    if(masterException.getSuppressed().length > 0) {
      throw masterException;
    }
  }

  public void acknowledge(Message message) {
    if(message.channelVersion != this.channelVersion.get()) {
      return;
    }
    tryToExecute(() -> {
      inChannel.basicAck(message.deliveryTag,false);
    });
  }

  protected class MessageConsumer extends DefaultConsumer {

    public MessageConsumer(Channel channel) {
      super(channel);
    }

    @Override
    public void handleShutdownSignal(String consumerTag,ShutdownSignalException sig) {
      log.warn("Consumer Shutdown");
    }

    @Override
    public void handleDelivery(String consumerTag,
                               Envelope envelope,
                               AMQP.BasicProperties properties,
                               byte[] body) throws IOException {
      var message = new Message(MessageType.valueOf(properties.getType()),body);

      if(properties.getMessageId() != null ) {
        message.withCorrelationId(properties.getMessageId());
      }

      if(properties.getAppId() != null ) {
        message.withId(properties.getAppId());
      }
      if(properties.getContentType() != null ) {
        message.withCategory(Category.valueOf(properties.getContentType()));
      }
      message.deliveryTag = envelope.getDeliveryTag();
      message.channelVersion = channelVersion.get();

      log.info("RECEIVE : "+message);
      messageQueue.add(message);
    }

  }


}

