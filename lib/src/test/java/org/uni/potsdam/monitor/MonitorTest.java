package org.uni.potsdam.monitor;

import static org.junit.jupiter.api.Assertions.*;

import java.time.Duration;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import org.apache.jena.query.Query;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.rdf.model.Model;
import org.apache.jena.rdf.model.ModelFactory;
import org.apache.jena.riot.Lang;
import org.junit.jupiter.api.Test;
import org.uni.potsdam.components.Monitor;
import org.uni.potsdam.connector.BasicConnector;
import org.uni.potsdam.connector.ServerConnector;
import org.uni.potsdam.rdf.CroissantBaker;
import org.uni.potsdam.rdf.RDFUtils;
import org.uni.potsdam.types.Message;

class MonitorTest {

  @Test
  public void monAndConnectorsTest() {
    assertDoesNotThrow(() -> {
      String queryExample = "resources/rdf/example_query_5.rq";
      String croissantExample = "resources/rdf/test.ttl";
      Model model = ModelFactory.createDefaultModel();
      RDFUtils.readAndAssign(model, croissantExample,Lang.TTL);
      Query sQuery = QueryFactory.read(queryExample);
      Monitor monitor = new Monitor(
        "localhost",5672,
        0.80,
        10,
        Duration.ofMinutes(30));
      // Manager man = new Manager(monitor);
      BasicConnector con = null;
      ServerConnector son = null;
      var exc = Executors.newCachedThreadPool();
      try {
        // start monitor and connectors
        exc.execute(monitor);

        // model and query are sent
        con = new BasicConnector("localhost",5672,new CroissantBaker(model),new ArrayBlockingQueue<Message>(10));
        son = new ServerConnector("localhost",5672,sQuery,new ArrayBlockingQueue<Message>(10));
        con.connect();
        son.connect();

        TimeUnit.SECONDS.sleep(1);

        // assert correct reception of model and queries in the monitor
        assertTrue( monitor.clientsResourcesGraph.getUnionModel().isIsomorphicWith(model));
        assertTrue(!monitor.queryQueue.isEmpty());

        TimeUnit.SECONDS.sleep(1);

        // assert correct reception of query by the client
        assertEquals(
          QueryFactory.create(new String(con.getNextMessage().body)),
          monitor.queryQueue.peek().query);

     } finally {
       Exception e = new Exception();
       if(con != null){
         try {
           con.close();
         } catch(Exception e1){
           e.addSuppressed(e1);
         }
       }
       if(son != null){
         try {
           son.close();
         } catch(Exception e1){
           e.addSuppressed(e1);
         }
       }
       exc.shutdownNow();
       exc.awaitTermination(5,TimeUnit.SECONDS);
       try {
         exc.close();
       } catch(Exception e1) {
         e.addSuppressed(e1);
       }
       if(e.getSuppressed().length > 0) {
         throw e;
       }
     }
    });
    
  }
} 
