package org.uni.potsdam.types;

/** High-level message kinds exchanged between M4ML components. */
public enum MessageType {
  /** Client dataset metadata advertisement. */
  CLIENT_METADATA,
  /** SPARQL query sent between the server and monitor or monitor and client. */
  SERVER_QUERY,
  /** Flower RPC request forwarded through the broker. */
  FLOWER_DATA_REQUEST,
  /** Flower RPC response returned through the broker. */
  FLOWER_DATA_RESPONSE,
  /** Liveness check used to verify that a client queue is available. */
  HEALTH_CHECK;
}
