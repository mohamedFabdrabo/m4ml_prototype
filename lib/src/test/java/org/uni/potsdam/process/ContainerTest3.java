package org.uni.potsdam.process;

import org.junit.jupiter.api.Test;
import org.testcontainers.containers.GenericContainer;
import org.testcontainers.containers.output.WaitingConsumer;
import org.testcontainers.rabbitmq.RabbitMQContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.utility.MountableFile;

import eu.rekawek.toxiproxy.Proxy;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import org.junit.jupiter.api.BeforeAll;

public class ContainerTest3 extends ContainerTest{

  static Path rqPath = Paths.get("resources/rdf/example_query_5.rq").toAbsolutePath();
  static Path[] models = new Path[] {
    Paths.get("resources/rdf/test.ttl").toAbsolutePath(),
  };
  static Path model = Paths.get("resources/rdf/test.ttl").toAbsolutePath();

  @Container
  static RabbitMQContainer rabbit = new RabbitMQContainer("rabbitmq:management")
    .withNetwork(network)
    .withNetworkAliases("rabbitmq");

  @Container
  static GenericContainer<?> monitor = 
  NodeContainerFactory.createBaseNode(network, "MONITOR")
    .withNetworkAliases("monitor")
    .dependsOn(rabbit)
    .withCommand("/opt/japp/bin/app", "monitor", "--rbmq-host=toxiproxy", "--strictness=0.80", "--max-synonyms=10");

  @BeforeAll
  static void proxies() throws Exception {
    Proxy rabbitProxy = client.createProxy("rabbitmq-proxy", "0.0.0.0:5672", "rabbitmq:5672");

    setToxics(rabbitProxy);
    rabbit.execInContainer("rabbitmq-plugins","enable","rabbitmq_event_exchange","rabbitmq_prometheus");

  }

  @Test
  public void testDeployment() throws Exception {
    
    GenericContainer<?> server = NodeContainerFactory.createBaseNode(network, "SERVER")
    .withNetworkAliases("superlink")
    .dependsOn(rabbit)
    .withCopyFileToContainer(
      MountableFile.forHostPath(rqPath),
      "/opt/query.rq")
    .withCopyFileToContainer(
      MountableFile.forHostPath(configPath),
      "/root/.flwr/config.toml")
    .withCopyFileToContainer(
      MountableFile.forHostPath(Path.of("../deployment/quickstart-docker")),
      "/quickstart-docker")
    .withCopyFileToContainer(MountableFile.forHostPath("../deployment/cifar-10-batches-py/data/test/server"), 
        "/quickstart-pytorch/partition_eval")
    .withWorkingDirectory("/quickstart-docker")
    .withCommand(
      "/opt/japp/bin/app",
      "server",
      "--rbmq-host=toxiproxy",
      "--query-path=/opt/query.rq"
    );
    server.start();
    assertTrue(server.isRunning());
    
    List<GenericContainer<?>> replicas = new ArrayList<>();

    for (int i = 0; i < AMOUNT_OF_CLIENTS; i++) {
      Path trainPath = Path.of(trainPart+i);
      Path testPath = Path.of(testPart+i);

      GenericContainer<?> client = NodeContainerFactory.createBaseNode(network, "CLIENT-" + i)
      .withNetworkAliases("client-" + i)
      .dependsOn(rabbit)
      .withCopyFileToContainer(MountableFile.forHostPath(trainPath), 
          "/quickstart-pytorch/partition_train")
      .withCopyFileToContainer(
        MountableFile.forHostPath(model),
    "/opt/model.ttl")
      .withCopyFileToContainer(MountableFile.forHostPath(testPath), 
          "/quickstart-pytorch/partition_eval")
      .withCommand(
        "/opt/japp/bin/app", "client",
        "--rbmq-host=toxiproxy",
        "--model-path=/opt/model.ttl"
      );
      client.start();
      replicas.add(client);
      assertTrue(client.isRunning());
    }

    WaitingConsumer consumer = new WaitingConsumer();
    server.followOutput(consumer);
    try {
      consumer.waitUntilEnd(10,TimeUnit.MINUTES);

    } catch (TimeoutException e) {
      fail("The expected activation log never appeared within 10 minutes.");
      server.close();
    }
    replicas.forEach(GenericContainer::close);
  }

}
