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
        long started = System.nanoTime();
        RDFDataMgr.read(stepModel, new ByteArrayInputStream(message.body),Lang.TTL);
        log.info("[M4ML_TIMING] component=monitor operation=rdf_parse duration_ns={} client_id={} message_id={} bytes={} triples={}",
            System.nanoTime() - started, message.id, message.correlationId, message.body.length, stepModel.size());

        // Step 1 - Extract Attributes
        // var attributes = extractAttributes(stepModel);

        // Step 2 - Add to synonym's list
        // attributes.forEach(synonymManager::processIncomingString);

        // Step 3 - Add incoming graph to global knowledge graph
        started = System.nanoTime();
        clientsResourcesGraph.addNamedModel(message.id,stepModel);
        log.info("[M4ML_TIMING] component=monitor operation=graph_insert duration_ns={} client_id={} message_id={}",
            System.nanoTime() - started, message.id, message.correlationId);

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
            started = System.nanoTime();
            var ids = applyQuery(info,stepModel);
            log.info("[M4ML_TIMING] component=monitor operation=sparql_select scope=client_graph duration_ns={} client_id={} query_id={} matches={}",
                System.nanoTime() - started, message.id, info.id, ids.size());
            if(!ids.isEmpty()) {
              started = System.nanoTime();
              var value = info.query.serialize().getBytes();
              log.info("[M4ML_TIMING] component=monitor operation=query_serialize duration_ns={} query_id={} bytes={}",
                  System.nanoTime() - started, info.id, value.length);
              if(!connector.publish( new Message(SERVER_QUERY,ids.peek(),info.id, value))) {
                clientsResourcesGraph.removeNamedModel(message.id);
                break;
              }
            }
          }
        }

      }

      case SERVER_QUERY -> {

        long started = System.nanoTime();
        Query serverQuery = QueryFactory.create(new String(message.body));
        log.info("[M4ML_TIMING] component=monitor operation=query_parse duration_ns={} query_id={} message_id={}",
            System.nanoTime() - started, message.id, message.correlationId);

        QueryInfo info = new QueryInfo(serverQuery,message.id, Instant.now());
        // embedSynonyms(info,synonymManager);

        started = System.nanoTime();
        Queue<String> matches = applyQuery(info,clientsResourcesGraph.getUnionModel());
        log.info("[M4ML_TIMING] component=monitor operation=sparql_select scope=union_graph duration_ns={} query_id={} matches={}",
            System.nanoTime() - started, info.id, matches.size());
        if(!matches.isEmpty()) {
          started = System.nanoTime();
          byte[] body = info.query.serialize().getBytes();
          log.info("[M4ML_TIMING] component=monitor operation=query_serialize duration_ns={} query_id={} bytes={}",
              System.nanoTime() - started, info.id, body.length);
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
