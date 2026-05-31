package org.uni.potsdam.connector;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayInputStream;
import java.io.InputStream;
import java.io.StringReader;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Test;
import org.uni.potsdam.rdf.CroissantBaker;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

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

class BasicConnectorTest {

  static final String TEST_MESSAGE = "HELLO THERE";
  static final MessageType TYPE = MessageType.CLIENT_METADATA;
  static final String MAIN_EXCHANGE = "main-E";

  /**
   * Initializes a BasicConnector and tests scenario in which QUEUE_SIZE clients connect to 
   * the monitor, sending their respective RDF-Model graphs.
   **/
  @Test
  public void connectorTest() {
    Path rqPath = Paths.get("resources/rdf/example_query_5.rq").toAbsolutePath();
    assertDoesNotThrow(() -> {
      Model model = ModelFactory.createDefaultModel();
      InputStream in = RDFDataMgr.open("resources/rdf/test.ttl");
      model.read(in,null,"TTL");

      try(
          var mon = new MonitorConnector("localhost",5672,new ArrayBlockingQueue<>(10));
          var con = new BasicConnector("localhost",5672,new CroissantBaker(model),new ArrayBlockingQueue<>(10));

          ) {
        mon.connect();
        con.connect();
        assertTrue(con.inConnection.isOpen() && con.inChannel.isOpen());
        assertTrue(con.outConnection.isOpen() && con.outChannel.isOpen());
        assertTrue(mon.inConnection.isOpen() && mon.inChannel.isOpen());
        assertTrue(mon.outConnection.isOpen() && mon.outChannel.isOpen());
        Message next = mon.getNextMessage();
        Model modelResult = ModelFactory.createDefaultModel();
        RDFDataMgr.read(modelResult, 
            new ByteArrayInputStream(next.body),
            Lang.TTL);

        assertTrue(modelResult.isIsomorphicWith(model));
        assertEquals(TYPE,next.type);

        Query query = QueryFactory.read(rqPath.toString());
        String result = "";
        try (QueryExecution qexec = QueryExecutionFactory.create(query, modelResult)) {
          ResultSet results = qexec.execSelect() ;
          assertTrue(results.hasNext());
          while (results.hasNext()) {
            QuerySolution soln = results.nextSolution() ;
            result = soln.get("val").toString();
            assertEquals(con.queueName,result);
          }
        }

        mon.publish(
            new Message(MessageType.CLIENT_METADATA,result, "12345",TEST_MESSAGE.getBytes()));

        next = con.getNextMessage();
        assertEquals(TYPE,next.type);
        assertEquals(TEST_MESSAGE,new String(next.body));


      } catch(Exception e){
        throw e;
      }
    });
  }
} 
