package org.uni.potsdam.adapters.gRPC;

import java.io.Closeable;
import java.time.Duration;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.uni.potsdam.adapters.handlers.CallbacksHandler;
import org.uni.potsdam.adapters.interceptors.Authentification;
import org.uni.potsdam.components.Server;
import org.uni.potsdam.types.Category;
import org.uni.potsdam.types.Message;

import flwr.proto.FabOuterClass;
import flwr.proto.FleetGrpc;
import flwr.proto.FleetOuterClass;
import flwr.proto.Heartbeat;
import flwr.proto.MessageOuterClass;
import flwr.proto.RunOuterClass;
import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;
import io.grpc.Metadata;
import io.grpc.stub.MetadataUtils;

/** Bridges broker messages to the Flower Fleet gRPC client API. */
public class FleetMethodHub implements Runnable,Closeable {

  /** Logger shared by Fleet RPC forwarding operations. */
  public static final Logger log = LoggerFactory.getLogger(FleetMethodHub.class);
  
  Map<Category,FleetGrpc.FleetStub> methodStubs;
  ArrayBlockingQueue<Message> messageQueue;
  ArrayBlockingQueue<Message> forwardQueue;
  Authentification authenticator;
  private final Set<ManagedChannel> channels = new HashSet<>();

  /**
   * Creates a hub with explicit message queues.
   * @param hostname Flower server hostname
   * @param flwrServerPort Flower Fleet gRPC port
   * @param forwardQueue queue receiving Flower RPC responses
   * @param messageQueue queue containing broker requests to forward
   */
  public FleetMethodHub(String hostname, int flwrServerPort, 
      ArrayBlockingQueue<Message> forwardQueue,
      ArrayBlockingQueue<Message> messageQueue) {
    methodStubs = new HashMap<>();
    authenticator = new Authentification(100);
    this.forwardQueue = forwardQueue;
    this.messageQueue = messageQueue;

    try {
      for (var method : Category.values()) { 
        authenticator.stubMetadata.put(method,new Metadata());
        var channel = ManagedChannelBuilder.forAddress(hostname, flwrServerPort)
          .usePlaintext()
          .maxInboundMessageSize(16*1024*1024)
          .build();
        channels.add(channel);
        var newStub = FleetGrpc.newStub(channel);
        methodStubs.put(method, 
          newStub
          .withWaitForReady()
          .withInterceptors(
            MetadataUtils.newAttachHeadersInterceptor(
            authenticator.getMetadata(method))
          )
        );
      }
    } catch(Exception e){
      log.error(e.getCause().getMessage());
      throw e;
    }
  }

  /** Creates a hub using the queues owned by a server component. */
  public FleetMethodHub(String hostname, int flwrServerPort, Server component) {
    this(hostname,flwrServerPort, component.messageQueue,component.forwardQueue);
  }

  /** Processes queued broker messages until interrupted. */
  @Override
  public void run() {
    while(!Thread.currentThread().isInterrupted()) {
      try {
        Message next = messageQueue.take();
        processMessage(next);
      } catch(InterruptedException e){
        Thread.currentThread().interrupt();
      }
    }
  }

  /** Dispatches one broker message to the corresponding Flower Fleet RPC. */
  public void processMessage(Message message) {
    try {
      authenticator.prepareAuthentification(message);

      var request = message.body;

      authenticator.assignAuthenticationMetadata(message);

      Category method = message.category;
      switch(method) {
        case REGISTER -> {
          FleetOuterClass.RegisterNodeFleetRequest createRequest = 
            FleetOuterClass.RegisterNodeFleetRequest.newBuilder()
            .setPublicKey(authenticator.getPublicKeyFor(message.id))
            .build();

          methodStubs.get(method).registerNode(createRequest, 
            new CallbacksHandler<>(message,forwardQueue));
        }
        case UNREGISTER -> {
          FleetOuterClass.UnregisterNodeFleetRequest deleteRequest = 
            FleetOuterClass.UnregisterNodeFleetRequest.parseFrom(request);

          methodStubs.get(method).unregisterNode(deleteRequest, 
            new CallbacksHandler<>(message,forwardQueue));
          authenticator.authentificationMap.remove(message.id);
        }
        case FAB -> {
          FabOuterClass.GetFabRequest fabRequest = 
            FabOuterClass.GetFabRequest.parseFrom(request);
          methodStubs.get(method).getFab(fabRequest, 
            new CallbacksHandler<>(message,forwardQueue));
        }
        case RUN -> {
          RunOuterClass.GetRunRequest runRequest = 
            RunOuterClass.GetRunRequest.parseFrom(request);
          methodStubs.get(method).getRun(runRequest, 
            new CallbacksHandler<>(message,forwardQueue));
        }
        case PULLMESSAGES -> {
          FleetOuterClass.PullMessagesRequest pullRequest = 
            FleetOuterClass.PullMessagesRequest.parseFrom(request);
          methodStubs.get(method).pullMessages(pullRequest, 
              new CallbacksHandler<>(message,forwardQueue));

        }
        case PUSHMESSAGES -> {
          FleetOuterClass.PushMessagesRequest pushRequest = 
            FleetOuterClass.PushMessagesRequest.parseFrom(request);
          methodStubs.get(method).pushMessages(pushRequest, 
            new CallbacksHandler<>(message,forwardQueue));
        }

        case HEARTBEAT -> {
          Heartbeat.SendNodeHeartbeatRequest heartBeatRequest =
            Heartbeat.SendNodeHeartbeatRequest.parseFrom(request);
          methodStubs.get(method).sendNodeHeartbeat(heartBeatRequest, 
              new CallbacksHandler<>(message,forwardQueue));
        }
        case PUSHOBJECT -> {
          MessageOuterClass.PushObjectRequest pushObjectRequest = 
            MessageOuterClass.PushObjectRequest.parseFrom(request);
          methodStubs.get(method).pushObject(pushObjectRequest, 
            new CallbacksHandler<>(message,forwardQueue));
        }

        case PULLOBJECT -> {
          MessageOuterClass.PullObjectRequest pullObjectRequest = 
            MessageOuterClass.PullObjectRequest.parseFrom(request);
          methodStubs.get(method).pullObject(pullObjectRequest, 
            new CallbacksHandler<>(message,forwardQueue));
        }

        case CONFIRMMESSAGE -> {
          MessageOuterClass.ConfirmMessageReceivedRequest confirmMessageRequest = 
            MessageOuterClass.ConfirmMessageReceivedRequest.parseFrom(request);
          methodStubs.get(method).confirmMessageReceived(confirmMessageRequest,
            new CallbacksHandler<>(message,forwardQueue));
        }

        case ACTIVATE -> {
          FleetOuterClass.ActivateNodeRequest receivedActivateRequest = 
            FleetOuterClass.ActivateNodeRequest.parseFrom(request);

          FleetOuterClass.ActivateNodeRequest activateRequest = 
            FleetOuterClass.ActivateNodeRequest.newBuilder()
            .setPublicKey(authenticator.getPublicKeyFor(message.id))
            .setHeartbeatInterval(receivedActivateRequest.getHeartbeatInterval())
            .build();

          methodStubs.get(method).activateNode(activateRequest, 
            new CallbacksHandler<>(message,forwardQueue));

        }
        case DEACTIVATE -> {
          FleetOuterClass.DeactivateNodeRequest deactivateRequest = 
          FleetOuterClass.DeactivateNodeRequest.parseFrom(request);

          methodStubs.get(method).deactivateNode(deactivateRequest, 
            new CallbacksHandler<>(message,forwardQueue));

        }
      }
    } catch(Exception e){
        throw new RuntimeException(e);
    }
  }

  /** Shuts down all gRPC channels owned by this hub. */
  @Override
  public void close() {
    for (ManagedChannel channel : channels) {
      try {
        if(channel != null) {
          channel.shutdown();
          if (!channel.awaitTermination(5, TimeUnit.SECONDS)) {
            channel.shutdownNow();
          }
        }
      } catch (InterruptedException e) {
        channel.shutdownNow();
        Thread.currentThread().interrupt();
      }
    }
    channels.clear();
  }
}
