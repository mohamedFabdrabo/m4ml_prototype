package org.uni.potsdam;

import picocli.CommandLine;
import picocli.CommandLine.Command;
import picocli.CommandLine.Option;
import picocli.CommandLine.Mixin;
import picocli.CommandLine.Spec;
import picocli.CommandLine.Model.CommandSpec;
import picocli.CommandLine.ParameterException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.uni.potsdam.process.ClientManager;
import org.uni.potsdam.process.MonitorManager;
import org.uni.potsdam.process.ServerManager;

import java.io.File;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

class ConnectionOptions {
  @Option(names = "--rbmq-host", required = true, description = "The hostname of the RabbitMQ broker.")
  String hostRBMQ;
  @Option(names = "--rbmq-port", defaultValue="5672", description = "The port of the RabbitMQ broker.")
  int portRBMQ;
}

/** Command-line entry point for starting the M4ML server, client, or monitor. */
@Command(
  name = "m4ml",
  subcommands = { App.ServerCmd.class, App.ClientCmd.class, App.MonitorCmd.class },
  mixinStandardHelpOptions = true,
  description = "M4ML component"
)
public class App implements Runnable {

  /**
   * Splits a command string into arguments while preserving quoted arguments.
   *
   * @param command command line to tokenize; {@code null} or empty input returns {@code null}
   * @return a process builder whose output can be captured by its process bundle, or {@code null}
   */
  public static ProcessBuilder createProcess(String command) {
    if(command != null && !command.isEmpty()){
      List<String> list = new ArrayList<>();
      Matcher m = Pattern.compile("([^\\s\"']+)|\"([^\"]*)\"|'([^']*)'").matcher(command);
      while (m.find()) {
        if (m.group(1) != null) list.add(m.group(1));
        else if (m.group(2) != null) list.add(m.group(2));
        else if (m.group(3) != null) list.add(m.group(3));
      }
      return new ProcessBuilder(list);
    } else {
      return null;
    }
  }

  /** Logger shared by the command-line commands. */
  public static final Logger log = LoggerFactory.getLogger(App.class);

  @Spec CommandSpec spec;

  /**
    * Runs the command-line application and exits with its result code.
    *
   * @param args command-line arguments
   */
  public static void main(String[] args) {
    int exitCode = new CommandLine(new App()).execute(args);
    System.exit(exitCode);
  }

  /** Reports a usage error when no subcommand is supplied. */
  @Override
  public void run() {
    throw new ParameterException(spec.commandLine(), "Missing required subcommand");
  }

  // --- MODE: SERVER ---
  @Command(name = "server", description = "Start Server Manager")
  static class ServerCmd implements Runnable {

    @Spec CommandSpec spec;

    @Mixin ConnectionOptions conn;

    @Option(names = "--query-path", required = true,
    description = "Path to the SPARQL query file (.rq).") String pathToQuery;

    @Option(names = "--cmd", defaultValue="",required = true) String rawCommand;

    @Override
    public void run() {
      java.nio.file.Path projectFile = java.nio.file.Paths.get("pyproject.toml");
      if (!java.nio.file.Files.exists(projectFile)) {
        throw new ParameterException(spec.commandLine(),
          "Missing 'pyproject.toml' in the current directory (" +
          System.getProperty("user.dir") +
          "). The server must be started from the Flower project root.");
      }
      log.info("Starting Server");
      ProcessBuilder pb = App.createProcess(rawCommand);
      var server = new ServerManager(conn.hostRBMQ,conn.portRBMQ, pathToQuery,pb);
      Runtime.getRuntime().addShutdownHook(new Thread(() -> {
        log.info("JVM shutdown hook invoked for server; stopping process manager");
        server.stop();
      }, "server-shutdown"));
      server.run();
      log.info("Closing Server");
    }
  }

  // --- MODE: CLIENT ---
  @Command(name = "client", description = "Start Client Manager")
  static class ClientCmd implements Runnable {

    @Spec CommandSpec spec;

    @Mixin ConnectionOptions conn;

    @Option(names = "--cmd", defaultValue="",required = true) String rawCommand;
    @Option(names = "--model-path", required = true, description = "Path to the local RDF model file. Only Turtle format (.ttl) is supported.")
    private File pathToModel;
    @Option(names = "--ttl", description = "Maximum Time-To-Live for queries. Use ISO-8601 duration format (e.g., PT30M for 30 minutes). Default: 30 minutes.") 
    Duration maxTTL = Duration.ofMinutes(30);

    @Override
    public void run() {
      if (!pathToModel.exists()) {
        throw new ParameterException(spec.commandLine(), "File not found: " + pathToModel);
      }
      if (!pathToModel.getName().toLowerCase().endsWith(".ttl")) {
        throw new ParameterException(spec.commandLine(), "Only .ttl files are supported.");
      }
      log.info("Starting Client");
      ProcessBuilder pb = App.createProcess(rawCommand);
      var client = new ClientManager(conn.hostRBMQ,conn.portRBMQ, maxTTL, pathToModel.getAbsolutePath(),pb);
      Runtime.getRuntime().addShutdownHook(new Thread(() -> {
        log.info("JVM shutdown hook invoked for client; stopping process manager");
        client.stop();
      }, "client-shutdown"));
      client.run();
      log.info("Closing Client");
    }
  }

  // --- MODE: MONITOR ---
  @Command(name = "monitor", description = "Start Monitor Manager")
  static class MonitorCmd implements Runnable {
    @Mixin ConnectionOptions conn;

    @Option(names = "--max-synonyms",required=true,description="Maximum number of synonyms considered for dataset's attributes or labels.") int maxSynonyms;
    @Option(names = "--strictness",required=true,description = "Similarity Threshold (0.0 to 1.0). 1.0 is an exact match.") double synonymStrictness;
    @Option(names = "--ttl", description = "Maximum Time-To-Live for queries. Use ISO-8601 duration format (e.g., PT30M for 30 minutes). Default: 30 minutes.") 
    Duration maxTTL = Duration.ofMinutes(30);

    @Override
    public void run() {
      log.info("Starting Monitor");
      var monitor = new MonitorManager(conn.hostRBMQ,conn.portRBMQ, synonymStrictness, maxSynonyms, maxTTL);
      Runtime.getRuntime().addShutdownHook(new Thread(() -> {
        log.info("JVM shutdown hook invoked for monitor; stopping process manager");
        monitor.stop();
      }, "monitor-shutdown"));
      monitor.run();
      log.info("Closing Monitor");
    }
  }
}
