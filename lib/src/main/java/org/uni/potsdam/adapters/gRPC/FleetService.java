package org.uni.potsdam.adapters.gRPC;

import flwr.proto.FleetGrpc;
import flwr.proto.FleetOuterClass;
import flwr.proto.Heartbeat;
import flwr.proto.MessageOuterClass;
import flwr.proto.RunOuterClass;
import flwr.proto.FabOuterClass;
import io.grpc.Grpc;
import io.grpc.InsecureServerCredentials;
import io.grpc.Server;
import io.grpc.ServerInterceptors;
import io.grpc.Status;
import io.grpc.stub.StreamObserver;

import java.util.HashMap;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.uni.potsdam.adapters.interceptors.GRPCServerSideInterceptor;
import org.uni.potsdam.components.Client;
import org.uni.potsdam.types.Category;
import org.uni.potsdam.types.Message;
import org.uni.potsdam.types.MessageType;

import com.google.protobuf.GeneratedMessage;
import com.google.protobuf.InvalidProtocolBufferException;
import com.google.protobuf.Parser;

public class FleetService extends FleetGrpc.FleetImplBase {

  private static final Logger log = LoggerFactory.getLogger(FleetService.class);
  ConcurrentHashMap<String,CompletableFuture<byte[]>> communicator;
  ArrayBlockingQueue<Message> messageQueue;
  String serverQ;

  public FleetService(Client component,String serverQ) {
    this(component.communicator,component.messageQueue);
    this.serverQ = serverQ;
  }

  public FleetService(ConcurrentHashMap<String,CompletableFuture<byte[]>> communicator,ArrayBlockingQueue<Message> messageQueue) {
    this.communicator = communicator;
    this.messageQueue = messageQueue;
  }

  public Server createGrpcServerAt(int port) {
    return Grpc
      .newServerBuilderForPort(port,InsecureServerCredentials.create())
      .maxInboundMessageSize(16*1024*1024)
      .addService(ServerInterceptors.intercept(this,new GRPCServerSideInterceptor()))
      .build();
  }

  @Override
  public void registerNode(FleetOuterClass.RegisterNodeFleetRequest request, StreamObserver<FleetOuterClass.RegisterNodeFleetResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.REGISTER, request, FleetOuterClass.RegisterNodeFleetResponse.parser(), responseObserver);
  }

  @Override
  public void activateNode(FleetOuterClass.ActivateNodeRequest request, StreamObserver<FleetOuterClass.ActivateNodeResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.ACTIVATE, request, FleetOuterClass.ActivateNodeResponse.parser(), responseObserver);
  }

  @Override
  public void deactivateNode(FleetOuterClass.DeactivateNodeRequest request, StreamObserver<FleetOuterClass.DeactivateNodeResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.DEACTIVATE, request, FleetOuterClass.DeactivateNodeResponse.parser(), responseObserver);
  }

  @Override
  public void unregisterNode(FleetOuterClass.UnregisterNodeFleetRequest request, StreamObserver<FleetOuterClass.UnregisterNodeFleetResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.UNREGISTER, request, FleetOuterClass.UnregisterNodeFleetResponse.parser(), responseObserver);
  }

  @Override
  public void pushMessages(FleetOuterClass.PushMessagesRequest request, StreamObserver<FleetOuterClass.PushMessagesResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.PUSHMESSAGES, request, FleetOuterClass.PushMessagesResponse.parser(), responseObserver);
  }

  @Override
  public void pushObject(MessageOuterClass.PushObjectRequest  request, StreamObserver<MessageOuterClass.PushObjectResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.PUSHOBJECT, request, MessageOuterClass.PushObjectResponse.parser(), responseObserver);
  }

  @Override
  public void getFab(FabOuterClass.GetFabRequest request, StreamObserver<FabOuterClass.GetFabResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.FAB, request, FabOuterClass.GetFabResponse.parser(), responseObserver);
  }

  @Override
  public void getRun(RunOuterClass.GetRunRequest request, StreamObserver<RunOuterClass.GetRunResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.RUN, request, RunOuterClass.GetRunResponse.parser(), responseObserver);
  }

  @Override
  public void sendNodeHeartbeat(Heartbeat.SendNodeHeartbeatRequest request, StreamObserver<Heartbeat.SendNodeHeartbeatResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.HEARTBEAT, request, Heartbeat.SendNodeHeartbeatResponse.parser(), responseObserver);
  }

  @Override
  public void pullMessages(FleetOuterClass.PullMessagesRequest request, StreamObserver<FleetOuterClass.PullMessagesResponse> responseObserver){
    forwardMessageAndWaitForResponse(Category.PULLMESSAGES, request, FleetOuterClass.PullMessagesResponse.parser(), responseObserver);
  }

  @Override
  public void pullObject(MessageOuterClass.PullObjectRequest  request, StreamObserver<MessageOuterClass.PullObjectResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.PULLOBJECT, request, MessageOuterClass.PullObjectResponse.parser(), responseObserver);
  }

  @Override
  public void confirmMessageReceived(MessageOuterClass.ConfirmMessageReceivedRequest request, StreamObserver<MessageOuterClass.ConfirmMessageReceivedResponse> responseObserver){
    forwardMessageAndWaitForResponse(Category.CONFIRMMESSAGE, request, MessageOuterClass.ConfirmMessageReceivedResponse.parser(), responseObserver);
  }

  public <T extends GeneratedMessage> void forwardMessageAndWaitForResponse(Category category, GeneratedMessage request, Parser<T> responseParser, StreamObserver<T> responseObserver) {
    // log.debug("SUPERNODE SENDING REQUEST : " + category + " : " + request);
    log.info("SUPERNODE SENDING REQUEST : " + category);
    String correlationId = java.util.UUID.randomUUID().toString();
    try {
      var message = new Message(
        MessageType.FLOWER_DATA_REQUEST,
        category,
        serverQ,
        request.toByteArray());
      message.correlationId = correlationId;
      communicator.put(correlationId,new CompletableFuture<>());
      messageQueue.add(message);

      byte[] responseData = communicator.get(correlationId).get();

      T serverResponse = responseParser.parseFrom(responseData);
      responseObserver.onNext(serverResponse);
      // log.debug("SUPERNODE RECEIVED MESSAGE : "+category + " : " + serverResponse);
      log.info("SUPERNODE RECEIVED MESSAGE : "+category);
      responseObserver.onCompleted();
    } catch(InvalidProtocolBufferException e){
       responseObserver.onError(Status.INVALID_ARGUMENT
           .withDescription("Invalid response received for the request")
           .withCause(e.getCause())
           .asRuntimeException());
    } catch(ExecutionException e){
       responseObserver.onError(Status.UNAVAILABLE
           .withDescription("Broker connection was lost during the request")
           .withCause(e.getCause())
           .asRuntimeException());
    } catch(InterruptedException e){
       responseObserver.onError(Status.UNAVAILABLE
           .withDescription("Broker connection was interrupted during the request")
           .withCause(e.getCause())
           .asRuntimeException());
    } finally {
      communicator.remove(correlationId);
    }
  }
}

