package org.uni.potsdam;

import static org.junit.jupiter.api.Assertions.*;

import java.beans.Statement;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.time.ZonedDateTime;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import org.apache.jena.query.QueryExecution;
import org.apache.jena.query.QueryExecutionFactory;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.query.QuerySolution;
import org.apache.jena.query.ResultSet;
import org.apache.jena.rdf.model.Model;
import org.apache.jena.rdf.model.ModelFactory;
import org.apache.jena.rdf.model.Property;
import org.apache.jena.rdf.model.RDFNode;
import org.apache.jena.rdf.model.Resource;
import org.apache.jena.riot.Lang;
import org.apache.jena.riot.RDFDataMgr;
import org.apache.jena.riot.RDFLanguages;
import org.junit.jupiter.api.Test;
import org.uni.potsdam.adapters.gRPC.FleetMethodHub;
import org.uni.potsdam.adapters.gRPC.FleetService;
import org.uni.potsdam.adapters.interceptors.GRPCServerSideInterceptor;
import org.uni.potsdam.components.Client;
import org.uni.potsdam.components.Monitor;
import org.uni.potsdam.components.Server;
import org.uni.potsdam.process.PythonPartitioner;
import org.uni.potsdam.rdf.CroissantBaker;
import org.uni.potsdam.rdf.CroissantVocab;
import org.uni.potsdam.rdf.QueryGenerator;
import org.uni.potsdam.rdf.RDFUtils;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import org.uni.potsdam.types.Message;


import io.grpc.Grpc;
import io.grpc.InsecureServerCredentials;
import io.grpc.ServerInterceptors;

public class MainTest {

  @Test
  public void partitionTest() throws Exception {

    String venvPath = "../deployment/env/bin/python";
    String scriptPath = "../deployment/cifar-10-batches-py/partition.py";
    String npzPath = "../deployment/cifar-10-batches-py/cifar10_complete.npz" ;
    String destPath = "../deployment/cifar-10-batches-py/" ;
    int partitions = 5;
    double alphaTrain = 0.2;
    double alphaTest = 0.5;

    assertDoesNotThrow(() -> {
      PythonPartitioner.runPartitioning(
        venvPath,
        scriptPath,
        npzPath,
        destPath,
        partitions,
        alphaTrain,
        alphaTest
      );
    });
    String data = "../deployment/cifar-10-batches-py/data";
    assertTrue(Files.exists(Path.of(data)));
  }

  @Test
  public void serverTest() throws Exception {
    var com = new ConcurrentHashMap<String,CompletableFuture<byte[]>>();
    var q = new ArrayBlockingQueue<Message>(10);
    var server = 
      Grpc.newServerBuilderForPort(9090, 
          InsecureServerCredentials.create())
      .addService(
        ServerInterceptors.intercept(
          new FleetService(com,q), 
          new GRPCServerSideInterceptor()))
      .build();
    server.start();
    server.awaitTermination(30,TimeUnit.SECONDS);
  }

  @Test
  public void localTest() throws Exception {
    var com = new ConcurrentHashMap<String,CompletableFuture<byte[]>>();
    var com2 = new ConcurrentHashMap<String,CompletableFuture<byte[]>>();
    var clientQ = new ArrayBlockingQueue<Message>(10);
    var clientQ2 = new ArrayBlockingQueue<Message>(10);
    var serverQ = new ArrayBlockingQueue<Message>(10);
    var server = 
      Grpc.newServerBuilderForPort(7070, 
          InsecureServerCredentials.create())
      .addService(
        ServerInterceptors.intercept(
          new FleetService(com,clientQ), 
          new GRPCServerSideInterceptor()))
      .build();
    server.start();

    var server2 = 
      Grpc.newServerBuilderForPort(7071, 
          InsecureServerCredentials.create())
      .addService(
        ServerInterceptors.intercept(
          new FleetService(com2,clientQ2), 
          new GRPCServerSideInterceptor()))
      .build();
    server2.start();

    assertDoesNotThrow(() -> {
      var exec = Executors.newCachedThreadPool();
      var nextQ = new ArrayBlockingQueue<Message>(10);
      var client = new FleetMethodHub("localhost", 9092,serverQ
        ,nextQ);

      var start = Instant.now();
      var end = start.plusSeconds(50);

      while(Instant.now().compareTo(end) < 0) {
        var message = clientQ.take().withId("TAKE");
        nextQ.add(message);

        var message2 = clientQ2.take().withId("TAKE2");
        nextQ.add(message2);

        for (int i = 0; i < 2; i++) {
          var response = serverQ.take();
          switch(response.routingKey) {
            case "TAKE" -> {
              com.get(response.correlationId).complete(response.body);
            }
            case "TAKE2" -> {
              com2.get(response.correlationId).complete(response.body);
            }
          }
        }
      }
      server.shutdownNow();
      exec.shutdownNow();
      server.awaitTermination(30,TimeUnit.SECONDS);
      exec.awaitTermination(30, TimeUnit.SECONDS);
    });
  }

  @Test
  public void main() throws Exception {
    String[] cifarLabels = {
      "airplane", "automobile", "bird", "cat", "deer",
      "dog", "frog", "horse", "ship", "truck"
    };
    List<HashSet<String>> synList = Arrays.stream(cifarLabels).map(s -> new HashSet<String>(List.of(s))).toList();

    QueryGenerator gen = new QueryGenerator(null, null);

    // Describe the requirements for the "train" RecordSet
    gen.withRecord("train", 500L);
    gen.withField("train", "image", CroissantVocab.ImageObject.toString(),null,"(32,32,3) uint8")
       .withField("train", "label", CroissantVocab.Integer.toString(),synList,null);

    gen.addKeyword("train:label", "objects");
    gen.addKeyword("train:label", "animals");
    gen.addSynonym("train:label", "classes");
    gen.addSynonym("train:label", "descriptions");
    gen.addLabelCounts("train:label", 10);

    // Generate the SPARQL string
    String sparqlQuery = gen.build(false);

    System.out.println(sparqlQuery);
    System.out.println();

    CroissantBaker cifar = new CroissantBaker("CIFAR10-Partition");
    cifar.setLastModified(ZonedDateTime.now());

    cifar.setIdentifier("UNODOSTRES");

    Resource train = cifar.addRecordSet(
      "train","Training subset",700L
    );
    Resource val = cifar.addRecordSet(
      "validation","Validation subset",700L
    );

    cifar.addField(train,"image",CroissantVocab.ImageObject,"data",null,"(32,32,3) uint8");
    var trainLabel =  cifar.addField(train,"label",CroissantVocab.Integer,"label",null,null);

    cifar.addField(val,"image",CroissantVocab.ImageObject,"data",null,"(32,32,3) uint8");
    var testLabel = cifar.addField(val,"label",CroissantVocab.Integer,"label",null,null);

    cifar.addKeywordsToField(trainLabel, List.of("objects","animals"));

    trainLabel.addProperty(CroissantVocab.itemCount,cifar.model.createTypedLiteral(10));
    testLabel.addProperty(CroissantVocab.itemCount,cifar.model.createTypedLiteral(10));
    var rng = new Random();
    for (int i = 0; i < cifarLabels.length; i++) {
      var label = cifar.createLabelEnumeration(cifarLabels[i], i,rng.nextLong());
      trainLabel.addProperty(CroissantVocab.enumeration,label);
      testLabel.addProperty(CroissantVocab.enumeration,label);
    }

    cifar.model.write(System.out,"TTL");

    try (QueryExecution qexec = QueryExecutionFactory.create(sparqlQuery, cifar.model)) {
      ResultSet results = qexec.execSelect() ;
      assertTrue(results.hasNext());
      while (results.hasNext()) {
        QuerySolution soln = results.nextSolution() ;
        System.out.println(soln);
      }
    }

  }

  @Test
  public void main2() {
    String modelExample = "resources/rdf/test.ttl";
    Model model = ModelFactory.createDefaultModel();
    RDFUtils.readAndAssign(model, modelExample,Lang.TTL);

    var baker = new CroissantBaker(model);
    baker.setIdentifier("TEST ID");
    baker.model.write(System.out,"TTL");
    System.out.println(RDFLanguages.nameToLang("BIG UFF"));
  }

  @Test
  public void networkTest() {
    String queryExample = "resources/rdf/example_query_5.rq";
    String modelExample = "resources/rdf/test2.json";
    String modelExample2 = "resources/rdf/test2.json";

    Model model = ModelFactory.createDefaultModel();
    RDFUtils.readAndAssign(model, modelExample, Lang.JSONLD11);

    Model model2 = ModelFactory.createDefaultModel();
    RDFUtils.readAndAssign(model2, modelExample2, Lang.JSONLD11);

    assertDoesNotThrow(() -> {
      var exec = Executors.newCachedThreadPool();
      try{

        Monitor monitor = new Monitor(
          "localhost",5672,
          0.80,
          10,
          Duration.ofMinutes(30));
        exec.execute(monitor);
        var originalQuery = QueryFactory.read(queryExample);
        var server = new Server("localhost",5672,originalQuery);
        var clientGrpc = new FleetMethodHub("localhost",9092,server);

        var client = new Client("localhost",5672,Duration.ofMinutes(30),model);
        var client2 = new Client("localhost",5672,Duration.ofMinutes(30),model2);

        exec.execute(server);

        exec.execute(client);
        exec.execute(client2);

        System.out.println("STUCK HERE");
        var nextValidQuery = client.queryQueue.take();
        var nextValidQuery2 = client2.queryQueue.take();

        // check system availability
        // accept query
        // spawn fleetService and flower process
        var serverQ = nextValidQuery.query.getBaseURI().substring(4);
        var serverQ2 = nextValidQuery2.query.getBaseURI().substring(4);

        assertEquals(serverQ, serverQ2);
        var fleet = new FleetService(client,serverQ);
        var fleet2 = new FleetService(client2,serverQ2);

        var serverGrpc = fleet.createGrpcServerAt(7070);
        serverGrpc.start();

        var serverGrpc2 = fleet2.createGrpcServerAt(7071);
        serverGrpc2.start();
        System.out.println("SLEEPING");
        TimeUnit.MINUTES.sleep(10);
      } finally {
        System.out.println("OUT");
        exec.shutdownNow();
        exec.awaitTermination(50, TimeUnit.SECONDS);
      }

      // var proc = new ProcessBuilder("flower-supernode","--insecure","--superlink","localhost:7070").start();
    });
  }

  @Test
  public void networkTest2() {
    String queryExample = "resources/rdf/example_query_5.rq";
    String modelExample = "resources/rdf/test2.json";
    String modelExample2 = "resources/rdf/test2.json";

    Model model = ModelFactory.createDefaultModel();
    RDFUtils.readAndAssign(model, modelExample, Lang.JSONLD11);

    Model model2 = ModelFactory.createDefaultModel();
    RDFUtils.readAndAssign(model2, modelExample2, Lang.JSONLD11);
        var originalQuery = QueryFactory.read(queryExample);

    assertDoesNotThrow(() -> {
      try(
        Monitor monitor = new Monitor( "localhost",5672, 0.80, 10, Duration.ofMinutes(30));
        var server = new Server("localhost",5672,originalQuery);
        var client = new Client("localhost",5672,Duration.ofMinutes(30),model);
        var client2 = new Client("localhost",5672,Duration.ofMinutes(30),model2);
        var hub = new FleetMethodHub("localhost",9092,server);
      ) {
        monitor.getNewExecutionHandle();
        server.getNewExecutionHandle();

        client.getNewExecutionHandle();
        client2.getNewExecutionHandle();
        System.out.println("STUCK HERE");
        var nextValidQuery = client.queryQueue.take();
        var nextValidQuery2 = client2.queryQueue.take();

        // check system availability
        // accept query
        // spawn fleetService and flower process
        var serverQ = nextValidQuery.query.getBaseURI().substring(4);
        var serverQ2 = nextValidQuery2.query.getBaseURI().substring(4);

        assertEquals(serverQ, serverQ2);
        var fleet = new FleetService(client,serverQ);
        var fleet2 = new FleetService(client2,serverQ2);

        var serverGrpc = fleet.createGrpcServerAt(7070);
        serverGrpc.start();

        var serverGrpc2 = fleet2.createGrpcServerAt(7071);
        serverGrpc2.start();
        System.out.println("SLEEPING");
        TimeUnit.MINUTES.sleep(10);
      } finally {
        System.out.println("OUT");
      }
    });
  }
}
