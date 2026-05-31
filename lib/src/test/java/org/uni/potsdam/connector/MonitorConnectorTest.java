package org.uni.potsdam.connector;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.StringReader;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.uni.potsdam.rdf.CroissantBaker;
import org.uni.potsdam.rdf.RDFUtils;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

import com.rabbitmq.client.AMQP;
import com.rabbitmq.client.ConnectionFactory;
import org.apache.jena.riot.RDFDataMgr;
import org.apache.jena.riot.Lang;
import org.apache.jena.query.Query;
import org.apache.jena.query.QueryExecution;
import org.apache.jena.query.QueryExecutionFactory;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.query.QuerySolution;
import org.apache.jena.query.ResultSet;
import org.apache.jena.rdf.model.*;

import static org.junit.jupiter.api.Assertions.*;

class MonitorConnectorTest {

  static final String MONITOR_QUEUE_IN = "monitor-QI";
  static final String MAIN_EXCHANGE = "main-E";
  static final int QUEUE_SIZE = 100;
  static final MessageType METADATA = MessageType.CLIENT_METADATA;
  static final MessageType SERVER_QUERY = MessageType.SERVER_QUERY;
  static final String QUERY_STRING = """
            PREFIX ex: <http://example.org/>
            SELECT ?val
            WHERE {
                <ex:id> <ex:name> ?val .
                FILTER(?val = "%s")
            }
            """;

  /**
   * Initializes a MonitorConnector and tests scenario in which QUEUE_SIZE clients connect to 
   * the monitor, sending their respective RDF-Model graphs.
   **/
  @Test
  public void connectorTest() {

    assertDoesNotThrow(() -> {
      try(
          var con = new MonitorConnector("localhost",5672,new ArrayBlockingQueue<>(10));
          var channel = new ConnectionFactory().newConnection().createChannel()
          ) {

        con.connect();
            
        Model modelResult = ModelFactory.createDefaultModel();
        for (int j = 0; j < QUEUE_SIZE; j++) {

          var ok = channel.queueDeclare();

          String message = """
              @prefix ex: <http://example.org/> .
            """;
          Model modelTest = ModelFactory.createDefaultModel();

          // Adding information to the model in a statement
          RDFDataMgr.read(modelTest, new StringReader(message),null,Lang.TTL);
          Resource s = modelTest.createResource("ex:id");
          Property p = modelTest.createProperty("ex:name");
          RDFNode o = modelTest.createLiteral(ok.getQueue());
          Statement stmt = modelTest.createStatement(s, p, o);
          modelTest.add(stmt);

          // serializing model
          ByteArrayOutputStream out = new ByteArrayOutputStream();
          RDFDataMgr.write(out, modelTest, Lang.TTL);

          // publishing client Information
          channel.basicPublish( 
              MAIN_EXCHANGE,
          "monitor.id",
          false,
          new AMQP.BasicProperties().builder()
            .type(MessageType.CLIENT_METADATA.toString())
            .build(),
            out.toByteArray()
          );
           
          final Message clientInfo = con.getNextMessage();

          // deserializing model and adding it to a global model
          RDFDataMgr.read(modelResult, 
              new ByteArrayInputStream(clientInfo.body),
              Lang.TTL);

          assertTrue(modelResult.containsAll(modelTest));
          assertEquals(METADATA,clientInfo.type);

          String queryStringOut = QUERY_STRING.formatted(ok.getQueue());

          channel.basicPublish( 
              MAIN_EXCHANGE,
          "monitor.query",
          false,
          new AMQP.BasicProperties().builder()
            .type(MessageType.SERVER_QUERY.toString())
            .build(),
            queryStringOut.getBytes()
          );

          final Message serverQuery = con.getNextMessage();
          String queryStringIn = new String(serverQuery.body);

          assertEquals(queryStringOut,queryStringIn);
          assertEquals(SERVER_QUERY,serverQuery.type);

            // Query global model and extract client's information (id)
           try (QueryExecution qexec = QueryExecutionFactory.create(queryStringIn, modelResult)) {
             ResultSet results = qexec.execSelect() ;
             assertTrue(results.hasNext());
             while (results.hasNext()) {
               QuerySolution soln = results.nextSolution() ;
               assertEquals(ok.getQueue(),soln.get("val").toString());
             }
           }

          channel.queueDelete(ok.getQueue());
        }

      } catch(Exception e){
        throw e;
      }
    });
  }

  @Test
  public void allConsTest() {
    assertDoesNotThrow(() -> {
      String queryExample = "resources/rdf/example_query_5.rq";
      String croissantExample = "resources/rdf/test.ttl";
      Model model = ModelFactory.createDefaultModel();
      RDFUtils.readAndAssign(model, croissantExample,Lang.TTL);
      Query sQuery = QueryFactory.read(queryExample);
      try(
        var mon = new MonitorConnector("localhost",5672,new ArrayBlockingQueue<>(10));
        var con = new BasicConnector("localhost",5672,new CroissantBaker(model),new ArrayBlockingQueue<>(10));
        var son = new ServerConnector("localhost",5672,sQuery,new ArrayBlockingQueue<>(10));
         ) {
        mon.connect();
        con.connect();
        son.connect();
        final Message clientInfo = mon.getNextMessage();
        Model modelResult = ModelFactory.createDefaultModel();
        RDFDataMgr.read(modelResult, 
            new ByteArrayInputStream(clientInfo.body),
            Lang.TTL);
        assertTrue(modelResult.isIsomorphicWith(model));
        assertEquals(METADATA,clientInfo.type);

        final Message serverQuery = mon.getNextMessage();
        String queryStringIn = new String(serverQuery.body);
        assertEquals(sQuery,QueryFactory.create(queryStringIn));
        assertEquals(SERVER_QUERY,serverQuery.type);

     }
    });
  }
} 
