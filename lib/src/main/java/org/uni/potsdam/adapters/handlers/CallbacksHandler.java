package org.uni.potsdam.adapters.handlers;

import java.util.concurrent.ArrayBlockingQueue;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.uni.potsdam.types.Category;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

import com.google.protobuf.GeneratedMessage;

import io.grpc.stub.StreamObserver;

public class CallbacksHandler<T extends  GeneratedMessage> implements StreamObserver<T> {

  private static final Logger log = LoggerFactory.getLogger(CallbacksHandler.class);

  private Category method;
  private String identifier;
  private String correlationId;
  private ArrayBlockingQueue<Message> forwardQueue;

  public CallbacksHandler(Message receivedMessage,
      ArrayBlockingQueue<Message> forwardQueue){
    this.method = receivedMessage.category;
    this.identifier = receivedMessage.id;
    this.forwardQueue = forwardQueue;
    this.correlationId = receivedMessage.correlationId;
  }

  @Override
  public void onNext(T value) {
    // log.debug("SUPERLINK " + method + " CALL RETURNED ANSWER : " + value);
    log.info("SUPERLINK " + method + " CALL");
    var message = new Message(
        MessageType.FLOWER_DATA_RESPONSE, 
        method,
        identifier,correlationId,value.toByteArray());
    forwardQueue.add(message);
}

  @Override
  public void onError(Throwable cause) {
    log.error("ERROR: " + cause);
  }

  @Override
  public void onCompleted() {
    log.info("SUPERLINK COMPLETED " + method);
  }
}


