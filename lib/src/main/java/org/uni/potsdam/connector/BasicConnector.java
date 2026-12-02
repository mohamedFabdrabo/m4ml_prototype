package org.uni.potsdam.connector;

import java.io.IOException;
import java.util.concurrent.ArrayBlockingQueue;

import org.uni.potsdam.rdf.CroissantBaker;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

/** Volatile client connector that advertises Croissant metadata after connecting. */
public class BasicConnector extends VolatileConnector {

  private CroissantBaker baker;

  /**
   * Creates a client connector.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param port broker port
   * @param model metadata builder to publish after connecting
   * @param queue queue for received messages
   * @throws IOException if connector setup fails
   */
  public BasicConnector(String hostRBMQ,int port, CroissantBaker  model,ArrayBlockingQueue<Message> queue) throws IOException {
    super(hostRBMQ,port,queue);
    this.baker = model;
  }

  /** Connects and publishes this client's dataset metadata. */
  @Override
  public void connect() {
    super.connect();
    long started = System.nanoTime();
    baker.setIdentifier(queueName);
    log.info("[M4ML_TIMING] component=supernode operation=rdf_identifier duration_ns={} client_id={}",
        System.nanoTime() - started, queueName);
    tryToExecute(() -> {
      long serializationStarted = System.nanoTime();
      byte[] metadata = baker.serialize();
      long elapsed = System.nanoTime() - serializationStarted;
      log.info("[M4ML_TIMING] component=supernode operation=rdf_serialize duration_ns={} client_id={} bytes={} triples={}",
          elapsed, queueName, metadata.length, baker.model.size());
      publish(new Message( 
        MessageType.CLIENT_METADATA,
    "monitor.metadata",
        metadata)
        .withId(queueName)
        .withCorrelationId(java.util.UUID.randomUUID().toString()));
    });
  }
  
}
