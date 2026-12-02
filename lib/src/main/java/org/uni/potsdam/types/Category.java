package org.uni.potsdam.types;

/** Flower RPC operation categories carried by broker messages. */
public enum Category {
  /** Register a Flower node. */
  REGISTER,
  /** Unregister a Flower node. */
  UNREGISTER,
  /** Request Flower application metadata. */
  FAB,
  /** Request Flower run metadata. */
  RUN,
  /** Pull messages from a Flower node. */
  PULLMESSAGES,
  /** Push messages to a Flower node. */
  PUSHMESSAGES,
  /** Send a Flower node heartbeat. */
  HEARTBEAT,
  /** Push an object to a Flower node. */
  PUSHOBJECT,
  /** Pull an object from a Flower node. */
  PULLOBJECT,
  /** Confirm receipt of a Flower message. */
  CONFIRMMESSAGE,
  /** Activate a Flower node. */
  ACTIVATE,
  /** Deactivate a Flower node. */
  DEACTIVATE
}
