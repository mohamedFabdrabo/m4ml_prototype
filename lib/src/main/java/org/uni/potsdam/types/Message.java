package org.uni.potsdam.types;

public class Message {

  public String routingKey;
  public final MessageType type;
  public Category category;
  public final byte[] body;
  public String id;
  public String correlationId;
  public long deliveryTag;
  public long channelVersion;

  public Message(MessageType type,String id) {
    this.type = type;
    this.id = id;
    this.body = null;
  }
  public Message(MessageType type,byte[] body) {
    this.type = type;
    this.body = body;
  }

  public Message(MessageType type,String rountingKey, byte[] body) {
    this.type = type;
    this.body = body;
    this.routingKey = rountingKey;
  }

  public Message(MessageType type,String rountingKey,String id, byte[] body) {
    this.type = type;
    this.body = body;
    this.routingKey = rountingKey;
    this.id = id;
  }

  public Message(MessageType type,Category category, byte[] body) {
    this.type = type;
    this.body = body;
    this.category = category;
  }

  public Message(MessageType type,Category category,String routingKey, byte[] body) {
    this.type = type;
    this.body = body;
    this.category = category;
    this.routingKey = routingKey;
  }

  public Message(MessageType type,Category category,String rountingKey,String correlationId, byte[] body) {
    this.type = type;
    this.body = body;
    this.routingKey = rountingKey;
    this.correlationId = correlationId;
    this.category = category;
  }

  public Message withRoutingKey(String routingKey) {
    this.routingKey = routingKey;
    return this;
  }

  public Message withId(String responseId) {
    this.id = responseId;
    return this;
  }

  public Message withCorrelationId(String correlationId) {
    this.correlationId = correlationId;
    return this;
  }

  public Message withCategory(Category category) {
    this.category = category;
    return this;
  }

  @Override
  public String toString() {
      return type + ":" +routingKey+":"+category+ ":"+ id+":"+correlationId+":"+body.length;
  }
}
