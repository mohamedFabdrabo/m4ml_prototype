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

/** Implements the Flower Fleet service by forwarding RPCs through the message broker. */
public class FleetService extends FleetGrpc.FleetImplBase {

  private static final Logger log = LoggerFactory.getLogger(FleetService.class);
  ConcurrentHashMap<String,CompletableFuture<byte[]>> communicator;
  ArrayBlockingQueue<Message> messageQueue;
  String serverQ;

  /**
   * Creates a service using a client component's communication state.
   * @param component client component receiving the forwarded requests
   * @param serverQ identifier of the Flower server queue
   */
  public FleetService(Client component,String serverQ) {
    this(component.communicator,component.messageQueue);
    this.serverQ = serverQ;
  }

  /**
   * Creates a service with explicit response tracking and request queues.
   * @param communicator map used to match responses to pending RPCs
   * @param messageQueue queue to which broker requests are submitted
   */
  public FleetService(ConcurrentHashMap<String,CompletableFuture<byte[]>> communicator,ArrayBlockingQueue<Message> messageQueue) {
    this.communicator = communicator;
    this.messageQueue = messageQueue;
  }

  /**
   * Builds a plaintext gRPC server hosting this Flower Fleet service.
   * @param port local TCP port to bind
   * @return an unstarted gRPC server
   */
  public Server createGrpcServerAt(int port) {
    return Grpc
      .newServerBuilderForPort(port,InsecureServerCredentials.create())
      .maxInboundMessageSize(16*1024*1024)
      .addService(ServerInterceptors.intercept(this,new GRPCServerSideInterceptor()))
      .build();
  }

  /** Forwards a Flower node registration request and returns its response. */
  @Override
  public void registerNode(FleetOuterClass.RegisterNodeFleetRequest request, StreamObserver<FleetOuterClass.RegisterNodeFleetResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.REGISTER, request, FleetOuterClass.RegisterNodeFleetResponse.parser(), responseObserver);
  }

  /** Forwards a Flower node activation request and returns its response. */
  @Override
  public void activateNode(FleetOuterClass.ActivateNodeRequest request, StreamObserver<FleetOuterClass.ActivateNodeResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.ACTIVATE, request, FleetOuterClass.ActivateNodeResponse.parser(), responseObserver);
  }

  /** Forwards a Flower node deactivation request and returns its response. */
  @Override
  public void deactivateNode(FleetOuterClass.DeactivateNodeRequest request, StreamObserver<FleetOuterClass.DeactivateNodeResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.DEACTIVATE, request, FleetOuterClass.DeactivateNodeResponse.parser(), responseObserver);
  }

  /** Forwards a Flower node unregistration request and returns its response. */
  @Override
  public void unregisterNode(FleetOuterClass.UnregisterNodeFleetRequest request, StreamObserver<FleetOuterClass.UnregisterNodeFleetResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.UNREGISTER, request, FleetOuterClass.UnregisterNodeFleetResponse.parser(), responseObserver);
  }

  /** Forwards messages to the Flower server and returns the result. */
  @Override
  public void pushMessages(FleetOuterClass.PushMessagesRequest request, StreamObserver<FleetOuterClass.PushMessagesResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.PUSHMESSAGES, request, FleetOuterClass.PushMessagesResponse.parser(), responseObserver);
  }

  /** Forwards an object upload request to the Flower server. */
  @Override
  public void pushObject(MessageOuterClass.PushObjectRequest  request, StreamObserver<MessageOuterClass.PushObjectResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.PUSHOBJECT, request, MessageOuterClass.PushObjectResponse.parser(), responseObserver);
  }

  /** Retrieves Flower application metadata. */
  @Override
  public void getFab(FabOuterClass.GetFabRequest request, StreamObserver<FabOuterClass.GetFabResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.FAB, request, FabOuterClass.GetFabResponse.parser(), responseObserver);
  }

  /** Retrieves Flower run metadata. */
  @Override
  public void getRun(RunOuterClass.GetRunRequest request, StreamObserver<RunOuterClass.GetRunResponse> responseObserver)  {
    forwardMessageAndWaitForResponse(Category.RUN, request, RunOuterClass.GetRunResponse.parser(), responseObserver);
  }

  /** Forwards a Flower node heartbeat request. */
  @Override
  public void sendNodeHeartbeat(Heartbeat.SendNodeHeartbeatRequest request, StreamObserver<Heartbeat.SendNodeHeartbeatResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.HEARTBEAT, request, Heartbeat.SendNodeHeartbeatResponse.parser(), responseObserver);
  }

  /** Retrieves pending Flower messages. */
  @Override
  public void pullMessages(FleetOuterClass.PullMessagesRequest request, StreamObserver<FleetOuterClass.PullMessagesResponse> responseObserver){
    forwardMessageAndWaitForResponse(Category.PULLMESSAGES, request, FleetOuterClass.PullMessagesResponse.parser(), responseObserver);
  }

  /** Retrieves an object from the Flower server. */
  @Override
  public void pullObject(MessageOuterClass.PullObjectRequest  request, StreamObserver<MessageOuterClass.PullObjectResponse> responseObserver) {
    forwardMessageAndWaitForResponse(Category.PULLOBJECT, request, MessageOuterClass.PullObjectResponse.parser(), responseObserver);
  }

  /** Confirms receipt of a Flower message. */
  @Override
  public void confirmMessageReceived(MessageOuterClass.ConfirmMessageReceivedRequest request, StreamObserver<MessageOuterClass.ConfirmMessageReceivedResponse> responseObserver){
    forwardMessageAndWaitForResponse(Category.CONFIRMMESSAGE, request, MessageOuterClass.ConfirmMessageReceivedResponse.parser(), responseObserver);
  }

  /**
   * Enqueues a Flower request and completes its gRPC response when the broker reply arrives.
   * @param category Flower operation to invoke
   * @param request serialized Flower request message
   * @param responseParser parser for the expected response type
   * @param responseObserver observer receiving the response or RPC error
   * @param <T> generated response message type
   */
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

