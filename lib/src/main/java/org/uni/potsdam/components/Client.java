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

public class Client extends RDFProcessor {

  public CroissantBaker baker;
  public ConcurrentHashMap<String,CompletableFuture<byte[]>> communicator;
  public Server serverGRPC;

  public Client(String hostRBMQ,int portRBMQ,Duration maxTTL,Model model) {
    this(hostRBMQ,portRBMQ,maxTTL, new CroissantBaker(model));
  }

  public Client(String hostRBMQ,int portRBMQ,Duration maxTTL,CroissantBaker baker) {
    super(hostRBMQ,portRBMQ,maxTTL);
    System.out.println("SUCCESS");
    this.communicator = new ConcurrentHashMap<String,CompletableFuture<byte[]>>();
    this.baker = baker;
  }

  @Override
  protected Connector getConnector() throws IOException {
    return new BasicConnector(hostRBMQ,portRBMQ,baker,messageQueue);
  }

  @Override
  protected void processMessage(Message message,Connector connector) {
    switch(message.type) {
      case SERVER_QUERY -> {
        Query serverQuery = QueryFactory.create(new String(message.body));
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
