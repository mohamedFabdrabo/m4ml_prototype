package org.uni.potsdam.adapters.gRPC;

import io.grpc.ManagedChannel;
import io.grpc.health.v1.HealthCheckRequest;
import io.grpc.health.v1.HealthCheckResponse;
import io.grpc.health.v1.HealthGrpc;
import io.grpc.stub.StreamObserver;
import java.util.concurrent.CompletableFuture;

/** Watches the health status of a gRPC service. */
public class GrpcHealthMonitor {
    private final HealthGrpc.HealthStub healthStub;

    /** Creates a health monitor for a managed gRPC channel. */
    public GrpcHealthMonitor(ManagedChannel channel) {
        this.healthStub = HealthGrpc.newStub(channel);
    }

    /**
     * Starts a health watch that fails if the service stops serving or the stream closes.
     * @param serviceName gRPC service name, or empty string for overall server health
     * @return future completed exceptionally when the service becomes unhealthy
     */
    public CompletableFuture<Void> watchHealth(String serviceName) {
        CompletableFuture<Void> healthFuture = new CompletableFuture<>();

        HealthCheckRequest request = HealthCheckRequest.newBuilder()
                .setService(serviceName) // Empty string for overall server health
                .build();

        healthStub.watch(request, new StreamObserver<HealthCheckResponse>() {
            @Override
            public void onNext(HealthCheckResponse response) {
                if (response.getStatus() != HealthCheckResponse.ServingStatus.SERVING) {
                    // Trigger failure if the server is no longer serving
                    healthFuture.completeExceptionally(
                        new RuntimeException("gRPC Service unhealthy: " + response.getStatus()));
                }
            }

            @Override
            public void onError(Throwable t) {
                // Connection lost or server crashed
                healthFuture.completeExceptionally(t);
            }

            @Override
            public void onCompleted() {
                // This shouldn't happen normally in a Watch stream unless server shuts down
                healthFuture.completeExceptionally(new RuntimeException("Health stream closed"));
            }
        });

        return healthFuture;
    }
}
