package org.uni.potsdam.types;

/** Mutable envelope for routing M4ML and Flower messages through RabbitMQ. */
public class Message {

  /** RabbitMQ routing key. */
  public String routingKey;
  /** High-level M4ML message kind. */
  public final MessageType type;
  /** Flower RPC category, when the message represents a Flower operation. */
  public Category category;
  /** Serialized message payload, or {@code null} for payload-free messages. */
  public final byte[] body;
  /** Sender or destination identifier carried as the message application ID. */
  public String id;
  /** Identifier used to correlate a request with its response. */
  public String correlationId;
  /** RabbitMQ delivery tag used to acknowledge this delivery. */
  public long deliveryTag;
  /** Broker channel generation associated with the delivery. */
  public long channelVersion;

  /** Creates a payload-free message associated with an identifier. */
  public Message(MessageType type,String id) {
    this.type = type;
    this.id = id;
    this.body = null;
  }
  /** Creates a message with a payload and no routing metadata. */
  public Message(MessageType type,byte[] body) {
    this.type = type;
    this.body = body;
  }

  /** Creates a message with a routing key and payload. */
  public Message(MessageType type,String rountingKey, byte[] body) {
    this.type = type;
    this.body = body;
    this.routingKey = rountingKey;
  }

  /** Creates a routed message with an identifier and payload. */
  public Message(MessageType type,String rountingKey,String id, byte[] body) {
    this.type = type;
    this.body = body;
    this.routingKey = rountingKey;
    this.id = id;
  }

  /** Creates a message with a Flower category and payload. */
  public Message(MessageType type,Category category, byte[] body) {
    this.type = type;
    this.body = body;
    this.category = category;
  }

  /** Creates a categorized message with a routing key and payload. */
  public Message(MessageType type,Category category,String routingKey, byte[] body) {
    this.type = type;
    this.body = body;
    this.category = category;
    this.routingKey = routingKey;
  }

  /** Creates a categorized message with routing and correlation metadata. */
  public Message(MessageType type,Category category,String rountingKey,String correlationId, byte[] body) {
    this.type = type;
    this.body = body;
    this.routingKey = rountingKey;
    this.correlationId = correlationId;
    this.category = category;
  }

  /** Sets the RabbitMQ routing key. */
  public Message withRoutingKey(String routingKey) {
    this.routingKey = routingKey;
    return this;
  }

  /** Sets the message identifier. */
  public Message withId(String responseId) {
    this.id = responseId;
    return this;
  }

  /** Sets the request-response correlation identifier. */
  public Message withCorrelationId(String correlationId) {
    this.correlationId = correlationId;
    return this;
  }

  /** Sets the Flower RPC category. */
  public Message withCategory(Category category) {
    this.category = category;
    return this;
  }

  /** Returns a compact representation of this message's routing metadata. */
  @Override
  public String toString() {
      return type + ":" +routingKey+":"+category+ ":"+ id+":"+correlationId+":"+body.length;
  }
}
