package org.uni.potsdam.connector;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;

import ch.qos.logback.classic.Logger;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import org.junit.jupiter.api.Test;
import org.uni.potsdam.components.AbstractComponent;
import org.uni.potsdam.components.Monitor;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

class OverheadTimingTest {
  private static class TestMonitor extends Monitor {
    TestMonitor() {
      super("localhost", 5672, 0.8, 10, Duration.ofMinutes(30));
    }

    void process(Message message, Connector connector) {
      processMessage(message, connector);
    }
  }

  private static class RecordingConnector extends Connector {
    final List<Message> published = new ArrayList<>();

    RecordingConnector() {
      super("localhost", 5672, new ArrayBlockingQueue<>(10));
    }

    @Override
    public boolean publish(Message message) {
      published.add(message);
      return true;
    }

    @Override
    protected void finish() {}
  }

  @Test
  void monitorLogsTimedProcessingWithoutChangingMatches() {
    Logger logger = (Logger) AbstractComponent.log;
    ListAppender<ILoggingEvent> appender = new ListAppender<>();
    appender.start();
    logger.addAppender(appender);
    try (TestMonitor monitor = new TestMonitor()) {
      RecordingConnector connector = new RecordingConnector();
      String query = "SELECT ?val WHERE { ?subject <urn:test:id> ?val }";
      Message metadata = new Message(MessageType.CLIENT_METADATA,
          "<urn:test:client> <urn:test:id> \"client-1\" .".getBytes(StandardCharsets.UTF_8))
          .withId("client-1").withCorrelationId("metadata-1");
      monitor.process(metadata, connector);
      Message request = new Message(MessageType.SERVER_QUERY, query.getBytes(StandardCharsets.UTF_8))
          .withId("server-1").withCorrelationId("request-1");
      monitor.process(request, connector);
      assertTrue(connector.published.stream().anyMatch(
          msg -> msg.type == MessageType.SERVER_QUERY && msg.routingKey.equals("client-1")));
      monitor.process(new Message(MessageType.CLIENT_METADATA,
          "<urn:test:client2> <urn:test:id> \"client-2\" .".getBytes(StandardCharsets.UTF_8))
          .withId("client-2").withCorrelationId("metadata-2"), connector);
      assertTrue(connector.published.stream().anyMatch(
          msg -> msg.type == MessageType.SERVER_QUERY && msg.routingKey.equals("client-2")));
      List<String> logs = appender.list.stream().map(ILoggingEvent::getFormattedMessage).toList();
      for (String operation : List.of("rdf_parse", "graph_insert", "query_parse",
          "sparql_select scope=union_graph", "sparql_select scope=client_graph", "query_serialize")) {
        assertTrue(logs.stream().anyMatch(line -> line.contains("operation=" + operation)
            && line.matches(".*duration_ns=[0-9]+.*")), operation);
      }
    } finally {
      logger.detachAppender(appender);
      appender.stop();
    }
  }
}
