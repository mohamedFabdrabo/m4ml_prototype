package org.uni.potsdam.components;

import org.uni.potsdam.connector.Connector;
import org.uni.potsdam.rdf.CroissantBaker;
import org.uni.potsdam.connector.BasicConnector;
import org.uni.potsdam.types.Message;

import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

import org.apache.jena.query.Query;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.rdf.model.Model;
import io.grpc.Server;

/** Client component that advertises dataset metadata and handles server queries. */
public class Client extends RDFProcessor {

  /** Metadata builder used to publish this client's dataset description. */
  public CroissantBaker baker;
  /** Pending Flower request responses, indexed by correlation identifier. */
  public ConcurrentHashMap<String,CompletableFuture<byte[]>> communicator;
  /** gRPC server used to expose Flower client operations, when configured. */
  public Server serverGRPC;

  /**
    * Creates a client using an RDF model as its dataset description.
    *
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param maxTTL maximum lifetime of queued queries
   * @param model RDF model describing the dataset
   */
  public Client(String hostRBMQ,int portRBMQ,Duration maxTTL,Model model) {
    this(hostRBMQ,portRBMQ,maxTTL, new CroissantBaker(model));
  }

  /**
   * Creates a client using a Croissant metadata builder.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param maxTTL maximum lifetime of queued queries
   * @param baker dataset metadata builder
   */
  public Client(String hostRBMQ,int portRBMQ,Duration maxTTL,CroissantBaker baker) {
    super(hostRBMQ,portRBMQ,maxTTL);
    System.out.println("SUCCESS");
    this.communicator = new ConcurrentHashMap<String,CompletableFuture<byte[]>>();
    this.baker = baker;
  }

  /** Creates the client connector and supplies its metadata and message queue. */
  @Override
  protected Connector getConnector() throws IOException {
    return new BasicConnector(hostRBMQ,portRBMQ,baker,messageQueue);
  }

  /** Routes server queries and Flower data messages to their client-side handlers. */
  @Override
  protected void processMessage(Message message,Connector connector) {
    switch(message.type) {
      case SERVER_QUERY -> {
        long started = System.nanoTime();
        Query serverQuery = QueryFactory.create(new String(message.body));
        log.info("[M4ML_TIMING] component=supernode operation=query_parse duration_ns={} server_id={} message_id={}",
            System.nanoTime() - started, message.id, message.correlationId);
        QueryInfo info = new QueryInfo(serverQuery,message.id, Instant.now());
        queryQueue.add(info);
      }

      case FLOWER_DATA_RESPONSE -> {
        communicator.get(message.correlationId).complete(message.body);
      }

      case FLOWER_DATA_REQUEST -> {
        if(!connector.publish(message)) {
          log.error("Failed to publish");
          detachAndClose();
        }
      }

      default -> {}
    }
  }

}
