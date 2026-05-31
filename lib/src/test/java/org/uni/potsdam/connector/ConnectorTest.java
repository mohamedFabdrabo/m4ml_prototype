package org.uni.potsdam.connector;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.util.concurrent.ArrayBlockingQueue;

import org.junit.jupiter.api.Test;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

import com.rabbitmq.client.AMQP;
import com.rabbitmq.client.BuiltinExchangeType;

class ConnectorTest {

  static final String TEST_MESSAGE = "HELLO THERE";
  static final MessageType TYPE = MessageType.CLIENT_METADATA;
  class Connecti extends Connector {
    public Connecti(String host,int port,ArrayBlockingQueue<Message> queue) throws IOException{
      super(host,port,queue);
      super.connect();
      inChannel.queueDeclare(
          "test", 
          false, 
          false, 
          false, 
          null);
      outChannel.exchangeDeclare("testE", BuiltinExchangeType.DIRECT);
      inChannel.queueBind("test", "testE", "");
      consumer = new MessageConsumer(inChannel);
      inChannel.basicConsume(
          "test",
        true,
        consumer
        );

      outChannel.basicPublish(
      "testE",
      "",
      false,
      new AMQP.BasicProperties().builder()
        .type(MessageType.CLIENT_METADATA.toString())
        .build(),
        TEST_MESSAGE.getBytes()
      );
    }

    @Override
    void finish() throws IOException {
      inChannel.queueDelete("test");
      outChannel.exchangeDelete("testE");
    }
  }

  @Test
  public void connectorTest() {
    assertDoesNotThrow(() -> {
      try(
          var con = new Connecti("localhost",5672,new ArrayBlockingQueue<>(10));
          ) {
        assertTrue(con.inConnection.isOpen() && con.inChannel.isOpen());
        assertTrue(con.outConnection.isOpen() && con.outChannel.isOpen());

        final Message next = con.getNextMessage();
        assertNotNull(next);
        assertEquals(TYPE,next.type);
        assertEquals(TEST_MESSAGE,new String(next.body));
      } catch(Exception e){
        throw e;
      }
    });
  }
} 
