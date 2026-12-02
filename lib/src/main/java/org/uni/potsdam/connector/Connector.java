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

/** Base RabbitMQ connector for consuming, acknowledging, and publishing M4ML messages. */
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

  /**
   * Creates a connector for a broker and incoming message queue.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param port broker port
   * @param queue queue receiving messages
   */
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

  /** Opens broker connections, channels, and message-consumer resources. */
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

  /**
   * Polls for the next message, returning {@code null} when the poll times out.
   * @return next received message, or {@code null} if no message arrived
   * @throws InterruptedException if the waiting thread is interrupted
   */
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

  /** Releases connector-specific broker resources before the connections close. */
  abstract void finish() throws IOException;

  /**
   * Publishes a message to the RabbitMQ broker.
   * Attaches relevant metadata to the header if available.
   * Confirms reception of the message by the broker and 
   * returns true, if the queue to which it was intended 
   * still exists.  
   */
  /**
   * Publishes a message and waits for broker confirmation.
   * @param message message to publish
   * @return {@code true} if routing succeeded
   */
  public boolean publish(Message message) {
    boolean discovery = message.type == MessageType.CLIENT_METADATA || message.type == MessageType.SERVER_QUERY;
    long started = discovery ? System.nanoTime() : 0;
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
    boolean routed = !routingFailed.getAndSet(false);
    if (discovery) {
      log.info("[M4ML_TIMING] operation=broker_publish_confirm duration_ns={} type={} id={} message_id={} routed={}",
          System.nanoTime() - started, message.type, message.id, message.correlationId, routed);
    }
    return routed;
  }

  /**
   * Close RabbitMQ connections if they are still open.
   */
  /** Closes open channels and connections, preserving cleanup failures as suppressed exceptions. */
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

  /** Acknowledges a delivered message if it belongs to the current channel generation. */
  public void acknowledge(Message message) {
    if(message.channelVersion != this.channelVersion.get()) {
      return;
    }
    tryToExecute(() -> {
      inChannel.basicAck(message.deliveryTag,false);
    });
  }

  /** Converts RabbitMQ deliveries to M4ML messages and queues them for processing. */
  protected class MessageConsumer extends DefaultConsumer {

    /** Creates a consumer bound to the supplied RabbitMQ channel. */
    public MessageConsumer(Channel channel) {
      super(channel);
    }

    /** Logs broker-initiated consumer shutdown. */
    @Override
    public void handleShutdownSignal(String consumerTag,ShutdownSignalException sig) {
      log.warn("Consumer Shutdown");
    }

    /** Converts a delivery and its metadata, then enqueues it for the component. */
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

