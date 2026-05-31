package org.uni.potsdam.process;

import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;
import org.testcontainers.containers.BindMode;
import org.testcontainers.containers.GenericContainer;
import org.testcontainers.containers.Network;
import org.testcontainers.containers.output.Slf4jLogConsumer;
import org.testcontainers.containers.output.WaitingConsumer;
import org.testcontainers.rabbitmq.RabbitMQContainer;
import org.testcontainers.toxiproxy.ToxiproxyContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import org.testcontainers.utility.DockerImageName;
import org.testcontainers.utility.MountableFile;

import eu.rekawek.toxiproxy.Proxy;
import eu.rekawek.toxiproxy.ToxiproxyClient;
import eu.rekawek.toxiproxy.model.ToxicDirection;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.lang.invoke.MethodHandles;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.AfterAll;

@Testcontainers
public class ContainerTest {

  static Network network = Network.newNetwork();

  static int AMOUNT_OF_CLIENTS = 2;
  static String venvPath = "../deployment/env/bin/python";
  static String scriptPath = "../deployment/cifar-10-batches-py/partition.py";
  static String npzPath = "../deployment/cifar-10-batches-py/cifar10_complete.npz" ;
  static String destPath = "../deployment/cifar-10-batches-py/" ;
  static String trainPart = "../deployment/cifar-10-batches-py/data/train/partition_";
  static String testPart = "../deployment/cifar-10-batches-py/data/test/partition_";

  static double alphaTrain = 0.2;
  static double alphaTest = 0.5;
  static Path configPath = Paths.get("../deployment/config.toml").toAbsolutePath();
  static ToxiproxyClient client;

  @Container
  static public ToxiproxyContainer toxiproxy = new ToxiproxyContainer("ghcr.io/shopify/toxiproxy:latest")
    .withNetwork(network)
    .withNetworkAliases("toxiproxy")
    // .withExposedPorts(8474)
    // .withEnv("LOG_LEVEL","debug")
    .withCommand("-proxy-metrics=true","-runtime-metrics=true","-host=0.0.0.0")
    .withLogConsumer(new Slf4jLogConsumer(org.slf4j.LoggerFactory.getLogger("TOXIPROXY")));

  @Container
  static GenericContainer<?> prometheus = new GenericContainer<>("prom/prometheus:latest")
    .withNetwork(network)
    .withNetworkAliases("prometheus")
    .withExposedPorts(9090)
    .dependsOn(toxiproxy)
    .withCopyFileToContainer(
      MountableFile.forHostPath(Path.of("./resources/prometheus/prometheus.yml")),
      "/etc/prometheus/prometheus.yml");

  @BeforeAll
  static void preSetup() throws Exception {
    assertTrue(toxiproxy.isRunning(), "Monitor should be running");
    if (!prometheus.isRunning()) {
        System.err.println("--- PROMETHEUS CRASH LOGS ---");
        System.err.println(prometheus.getLogs());
        System.err.println("-----------------------------");
    }
    assertTrue(prometheus.isRunning(), "Prometheus should be running");
    System.out.println("PROMETHEUS: "+prometheus.getMappedPort(9090));
    // System.out.println("TOXIPROXY: "+toxiproxy.getMappedPort(8474));

    client = new ToxiproxyClient(toxiproxy.getHost(), toxiproxy.getControlPort());

    PythonPartitioner.runPartitioning(
      venvPath,
      scriptPath,
      npzPath,
      destPath,
      AMOUNT_OF_CLIENTS,
      alphaTrain,
      alphaTest
    );
  }

  static void setToxics(Proxy proxy) throws IOException {
    // Testing constricted connectionsa - rate in KBs
    // proxy.toxics().bandwidth("Band-Up", ToxicDirection.UPSTREAM,250).setToxicity(0.5f);
    // proxy.toxics().bandwidth("Band-Down", ToxicDirection.DOWNSTREAM,250).setToxicity(0.5f);

    // Testing slow connections - rate in Milliseconds
    // proxy.toxics().latency("Latency-Up", ToxicDirection.DOWNSTREAM, 1000).setJitter(100).setToxicity(0.5f);
    // proxy.toxics().latency("Latency-Down", ToxicDirection.UPSTREAM, 1000).setJitter(100).setToxicity(0.5f);

    // Testing mid-transfer failures - rate in Milliseconds
    // proxy.toxics().timeout("Timeout-Up", ToxicDirection.DOWNSTREAM, 1000).setToxicity(0.5f);
    // proxy.toxics().timeout("Timeout-Down", ToxicDirection.UPSTREAM, 1000).setToxicity(0.5f);

    // Testing Retries - Kills a connection in one direction - timeout defines delay until connection is closed 
    // proxy.toxics().resetPeer("Reset-Up", ToxicDirection.UPSTREAM, 0).setToxicity(0.15f);
    // proxy.toxics().resetPeer("Reset-Down", ToxicDirection.DOWNSTREAM, 0).setToxicity(0.15f);
  }

  @AfterAll
  static void teardown() throws Exception {

    // Unique filename per class
    String target = "./resources/prometheus/" + System.nanoTime() + "_results.tar";

    prometheus.execInContainer("tar", "-cf", "/tmp/data.tar", "-C", "/prometheus", ".");
    prometheus.copyFileFromContainer("/tmp/data.tar", target);
  }

}
