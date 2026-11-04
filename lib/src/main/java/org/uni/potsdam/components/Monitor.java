package org.uni.potsdam.components;

import org.uni.potsdam.connector.Connector;
import org.uni.potsdam.connector.MonitorConnector;
import static org.uni.potsdam.types.MessageType.*;
import org.uni.potsdam.types.Message;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.util.Queue;

import org.apache.jena.rdf.model.Model;
import org.apache.jena.rdf.model.ModelFactory;
import org.apache.jena.riot.Lang;
import org.apache.jena.riot.RDFDataMgr;
import org.apache.jena.query.Dataset;
import org.apache.jena.query.DatasetFactory;
import org.apache.jena.query.Query;
import org.apache.jena.query.QueryFactory;

/** Monitor component that stores client metadata and distributes matching queries. */
public class Monitor extends RDFProcessor {

  /** Dataset containing the metadata graphs advertised by connected clients. */
  public Dataset clientsResourcesGraph;
  // public SynonymManager synonymManager;

  /**
   * Creates a monitor for the broker and query-matching configuration.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param synonymStrictness minimum synonym similarity threshold
   * @param minSynonyms maximum number of candidate synonyms
   * @param maxTTL maximum lifetime of registered queries
   */
  public Monitor(String hostRBMQ,int portRBMQ,double synonymStrictness,int minSynonyms,Duration maxTTL) {
    super(hostRBMQ,portRBMQ,maxTTL);
    clientsResourcesGraph = DatasetFactory.create();
    // synonymManager = new SynonymManager(synonymStrictness, minSynonyms);
  }

  /** Creates the monitor's RabbitMQ connector. */
  @Override
  public Connector getConnector() throws IOException {
    return new MonitorConnector(hostRBMQ,portRBMQ,messageQueue);
  }

  /** Stores client metadata and evaluates queries received through the broker. */
  @Override
  protected void processMessage(Message message,Connector connector) {

    switch(message.type) {

      case CLIENT_METADATA -> {
        // Step 0 - Check graph
        Model stepModel = ModelFactory.createDefaultModel();
        RDFDataMgr.read(stepModel, new ByteArrayInputStream(message.body),Lang.TTL);

        // Step 1 - Extract Attributes
        // var attributes = extractAttributes(stepModel);

        // Step 2 - Add to synonym's list
        // attributes.forEach(synonymManager::processIncomingString);

        // Step 3 - Add incoming graph to global knowledge graph
        clientsResourcesGraph.addNamedModel(message.id,stepModel);

        // Step 4 - Proof if incoming client fulfills requirements of stored queries
        // and publish if active
        var it = queryQueue.iterator();
        while(it.hasNext()) {
          QueryInfo info = it.next();
          if( !connector.publish(new Message(HEALTH_CHECK,info.id))
              || Duration.between(Instant.now(), info.creationTime).compareTo(maxTTL) > 0)  {
            it.remove();
          } else {
            // embedSynonyms(info,synonymManager);
            var ids = applyQuery(info,stepModel);
            if(!ids.isEmpty()) {
              var value = info.query.serialize().getBytes();
              if(!connector.publish( new Message(SERVER_QUERY,ids.peek(),info.id, value))) {
                clientsResourcesGraph.removeNamedModel(message.id);
                break;
              }
            }
          }
        }

      }

      case SERVER_QUERY -> {

        Query serverQuery = QueryFactory.create(new String(message.body));

        QueryInfo info = new QueryInfo(serverQuery,message.id, Instant.now());
        // embedSynonyms(info,synonymManager);

        Queue<String> matches = applyQuery(info,clientsResourcesGraph.getUnionModel());
        if(!matches.isEmpty()) {
          byte[] body = info.query.serialize().getBytes();
          for( String match : matches) {
            if(!connector.publish( new Message(SERVER_QUERY,match,info.id, body))) {
              clientsResourcesGraph.removeNamedModel(message.id);
            }
          }
        } 
        queryQueue.add(info);
      }
      default -> {}
    }
  }

  /** Returns {@link ComponentStatus#CLOSED} when stopped, otherwise {@link ComponentStatus#WORKING}. */
  @Override
  public ComponentStatus getStatus() {
    if (currentExecution == null || currentExecution.isDone()) {
      return ComponentStatus.CLOSED;
    }
    return ComponentStatus.WORKING;
  }

}
