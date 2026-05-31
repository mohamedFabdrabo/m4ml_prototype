package org.uni.potsdam.process;

import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;
import org.testcontainers.containers.GenericContainer;
import org.testcontainers.containers.output.WaitingConsumer;
import org.testcontainers.containers.wait.strategy.Wait;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.utility.DockerImageName;
import org.testcontainers.utility.MountableFile;

import eu.rekawek.toxiproxy.Proxy;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import org.junit.jupiter.api.BeforeAll;

public class ContainerTest2 extends ContainerTest {

  @Container
  static GenericContainer<?> superlink = new GenericContainer<>(
    DockerImageName.parse("node:v2.0")
  )
  .withNetwork(network)
  .withNetworkAliases("superlink")
  .withCommand( "flower-superlink","--insecure")
  .waitingFor(Wait.forLogMessage(".*Starting Flower SuperLink.*\\n", 1))
  .withLogConsumer(new org.testcontainers.containers.output.Slf4jLogConsumer(
    LoggerFactory.getLogger("SUPERLINK")));

  @Container
  static GenericContainer<?> flowerPython = new GenericContainer<>(
    DockerImageName.parse("node:v2.0")
  )
  .withNetwork(network)
  .withNetworkAliases("flower")
  .withCopyFileToContainer(
    MountableFile.forHostPath(configPath),
    "/root/.flwr/config.toml")
  .withCopyFileToContainer(
    MountableFile.forHostPath(Path.of("../deployment/quickstart-docker")),
    "/quickstart-docker")
  .withWorkingDirectory("/quickstart-docker")
  .dependsOn(superlink)
  .withCommand( "flwr run . remote-deployment --stream")
  .withLogConsumer(new org.testcontainers.containers.output.Slf4jLogConsumer(
    LoggerFactory.getLogger("FLOWER_RUN")));

  @BeforeAll
  static void proxies() throws Exception {
    Proxy flowerProxy = client.createProxy("flower-proxy", "0.0.0.0:9092", "superlink:9092");
    setToxics(flowerProxy);
  }

  @Test
  public void testDeployment() throws Exception {
    List<GenericContainer<?>> replicas = new ArrayList<>();
    for (int i = 0; i < AMOUNT_OF_CLIENTS; i++) {
      Path trainPath = Path.of(trainPart+i);
      Path testPath = Path.of(testPart+i);
      GenericContainer<?> client = new GenericContainer<>( DockerImageName.parse("node:v2.0"))
      .withNetwork(network)
      .withNetworkAliases("node-" + i)
      .dependsOn(superlink,toxiproxy)
      .withCopyFileToContainer(MountableFile.forHostPath(trainPath), 
          "/quickstart-pytorch/partition_train")
      .withCopyFileToContainer(MountableFile.forHostPath(testPath), 
          "/quickstart-pytorch/partition_eval")
      .withCommand("bash","-c","flower-supernode --insecure --superlink toxiproxy:9092")
      .withLogConsumer(new org.testcontainers.containers.output.Slf4jLogConsumer(
        LoggerFactory.getLogger("FLOWER_NODE_"+i)));
      client.start();
      replicas.add(client);
      assertTrue(client.isRunning());
    }
    WaitingConsumer consumer = new WaitingConsumer();
    flowerPython.followOutput(consumer);
    try {
      consumer.waitUntilEnd(10,TimeUnit.MINUTES);

    } catch (TimeoutException e) {
      fail("The expected activation log never appeared within 30 seconds.");
    }
    replicas.forEach(GenericContainer::close);
  }

}
