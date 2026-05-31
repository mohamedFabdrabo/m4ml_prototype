package org.uni.potsdam.process;

import org.slf4j.LoggerFactory;
import org.testcontainers.containers.GenericContainer;
import org.testcontainers.containers.Network;
import org.testcontainers.containers.output.Slf4jLogConsumer;
import org.testcontainers.utility.DockerImageName;
import org.testcontainers.utility.MountableFile;
import java.nio.file.Path;

public class NodeContainerFactory {

  private static final String IMAGE_NAME = "node:v2.0";
  private static final String JAPP_DEST = "/opt/japp";
  private static final String JAPP_ORIG = "../app/build/install/app";

  public static GenericContainer<?> createBaseNode(Network network, String logName) {
    return new GenericContainer<>(DockerImageName.parse(IMAGE_NAME))
      .withNetwork(network)
      .withEnv("JAVA_TOOL_OPTIONS", "-Xmx512m")
      .withCopyFileToContainer(MountableFile.forHostPath(JAPP_ORIG), JAPP_DEST)
      .withCreateContainerCmdModifier(cmd -> {
          cmd.getHostConfig()
             .withMemory(2L * 1024 * 1024 * 1024)
             .withMemorySwap(2L * 1024 * 1024 * 1024);
      })
      .withLogConsumer(new Slf4jLogConsumer(LoggerFactory.getLogger(logName)));
  }
}
