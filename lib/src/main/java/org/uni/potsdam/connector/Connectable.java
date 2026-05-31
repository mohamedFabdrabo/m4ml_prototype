package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.stream.IntStream;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.rabbitmq.client.AlreadyClosedException;

public interface Connectable extends AutoCloseable {

  public static final Logger log = LoggerFactory.getLogger(Connectable.class);
  
  // Global Communication Parameters 

  // RabbitMQ
  static final String MAIN_EXCHANGE = "main-E";

  // Recovery
  static final int COMMUNICATION_TRIES = 4;
  static final double BASE = 2;
  static final int QUEUE_SIZE = 100;
  static final int PUBLISH_TIMEOUT_MILLIS = 10000;
  public static final int TIMEOUT_SECONDS = (int)Math.ceil(IntStream.range(1,COMMUNICATION_TRIES).mapToDouble(exp -> Math.pow(BASE,exp)).sum());
  static final int TIMEOUT_MILLIS = TIMEOUT_SECONDS*1000;

  // Communication
  static interface ChannelFunction {
    public void execute() throws IOException,AlreadyClosedException,TimeoutException,InterruptedException;
  } 

  /**
   * Try to connect to message broker and execute a message processing method.
   * If unsuccessful rely on exponential back-off until connection is successful 
   * or give up, closing all connections.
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

  @Override
  public void close() throws IOException;
}

