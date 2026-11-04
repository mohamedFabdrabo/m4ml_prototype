package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.stream.IntStream;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.rabbitmq.client.AlreadyClosedException;

/** Contract for connecting to and communicating through the message broker. */
public interface Connectable extends AutoCloseable {

  /** Logger shared by connector implementations. */
  public static final Logger log = LoggerFactory.getLogger(Connectable.class);
  
  // Global Communication Parameters 

  // RabbitMQ
  /** RabbitMQ topic exchange shared by M4ML connectors. */
  static final String MAIN_EXCHANGE = "main-E";

  // Recovery
  /** Maximum attempts made by {@link #tryToExecute(ChannelFunction)}. */
  static final int COMMUNICATION_TRIES = 4;
  /** Exponential retry base. */
  static final double BASE = 2;
  /** Default maximum number of queued messages. */
  static final int QUEUE_SIZE = 100;
  /** Timeout for broker publisher confirmations, in milliseconds. */
  static final int PUBLISH_TIMEOUT_MILLIS = 10000;
  /** Timeout used for broker connection and message polling, in seconds. */
  public static final int TIMEOUT_SECONDS = (int)Math.ceil(IntStream.range(1,COMMUNICATION_TRIES).mapToDouble(exp -> Math.pow(BASE,exp)).sum());
  /** Broker polling timeout, in milliseconds. */
  static final int TIMEOUT_MILLIS = TIMEOUT_SECONDS*1000;

  // Communication
  /** Broker operation executed with retry handling. */
  static interface ChannelFunction {
    /** Performs one attempt of the broker operation. */
    public void execute() throws IOException,AlreadyClosedException,TimeoutException,InterruptedException;
  } 

  /**
   * Try to connect to message broker and execute a message processing method.
   * If unsuccessful rely on exponential back-off until connection is successful 
   * or give up, closing all connections.
   */
  /**
   * Retries a broker operation with exponential backoff, then closes the connection on failure.
   * @param func operation to execute
   * @throws IllegalStateException if all communication attempts fail
   */
  default void tryToExecute(ChannelFunction func) throws IllegalStateException {
    for( int tries = 1; tries <= COMMUNICATION_TRIES; tries++) {
      try {
        try{
          func.execute();
          return;
        } catch(IOException ioE){
          int sleepTime = (int) Math.pow(BASE, tries);
          log.warn("Message System offline. Retrying in {}s", sleepTime);
          log.debug("Error details: {}", (ioE.getCause() != null) ? ioE.getCause().getMessage() : ioE.getMessage());
          TimeUnit.SECONDS.sleep(sleepTime);
        } catch(TimeoutException ioT) {
          log.error("Published message didn't get acknowledged in time. Trying again.");
        }
      } catch(InterruptedException intE){
        Thread.currentThread().interrupt();
        break;
      }
    }
    try {
      log.warn("Failed to reach message broker. Closing connection.");
      close();
    } catch(IOException e) {
      log.error("Failed to execute method in "+COMMUNICATION_TRIES+" tries. Shutting down.");
    }
    throw new IllegalStateException("Amount of allowed communication attempts exceeded.");
  }

  /** Closes broker resources held by this connector. */
  @Override
  public void close() throws IOException;
}

