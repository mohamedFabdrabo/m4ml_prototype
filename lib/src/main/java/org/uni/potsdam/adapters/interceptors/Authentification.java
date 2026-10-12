package org.uni.potsdam.adapters.interceptors;

import io.grpc.Metadata;

import org.bouncycastle.jcajce.provider.BouncyCastleFipsProvider;
import org.bouncycastle.util.io.pem.PemObject;
import org.bouncycastle.util.io.pem.PemWriter;

import java.io.IOException;
import java.io.StringWriter;
import java.security.*;
import java.security.spec.ECGenParameterSpec;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.uni.potsdam.types.Category;
import org.uni.potsdam.types.Message;

import com.google.protobuf.ByteString;

/** Creates and stores the per-node keys and signed timestamps used by Flower authentication. */
public class Authentification implements FlowerAdapter{

  private int proto_methods = Category.values().length;
  /** Authentication tokens indexed by Flower node identifier. */
  public ConcurrentHashMap<String, AuthentificationToken> authentificationMap;
  /** gRPC metadata headers populated for each Flower operation category. */
  public Map<Category,Metadata> stubMetadata;

  /** Creates authentication state with the given initial map capacity. */
  public Authentification(int initialCapacity) {
    authentificationMap = new ConcurrentHashMap<>(initialCapacity);
    stubMetadata = new HashMap<Category,Metadata>(proto_methods);
  }

  /** Prepares authentication material for the node and operation described by a message. */
  public void prepareAuthentification(Message message) throws InvalidAlgorithmParameterException, NoSuchAlgorithmException, NoSuchProviderException, SignatureException, InvalidKeyException, IOException {
    prepareAuthentification(message.category,message.id);
  }

  /** Returns the PEM-encoded public key for a previously initialized node. */
  public ByteString getPublicKeyFor(String nodeIdentifier) {
    return ByteString.copyFrom(authentificationMap.get(nodeIdentifier).getPublicKey());
  }

  /** Creates a key pair on first use or signs a fresh timestamp for the node and operation. */
  public void prepareAuthentification(Category methodIdentifier, String nodeIdentifier) throws InvalidAlgorithmParameterException, NoSuchAlgorithmException, NoSuchProviderException, SignatureException, InvalidKeyException, IOException {

    AuthentificationToken oldToken = authentificationMap.get(nodeIdentifier);

    if (oldToken != null) {
      oldToken.setTimestamp(methodIdentifier,createFlowerTimestamp());
      oldToken.signTimestamp(methodIdentifier);

    }else{
      Security.addProvider(new BouncyCastleFipsProvider());
      KeyPairGenerator keyGen = KeyPairGenerator.getInstance(CRYPTOALGORITHM, CRYPTOPROVIDER);
      keyGen.initialize(new ECGenParameterSpec(CURVENAME));
      KeyPair keyPair = keyGen.generateKeyPair();
      PrivateKey privateKey = keyPair.getPrivate();
      String pem = getString(keyPair);

      byte[] public_key = pem.getBytes();
      AuthentificationToken newToken = new AuthentificationToken(
        new HashMap<Category,String>(proto_methods),
        public_key,
        new HashMap<Category,byte[]>(proto_methods), 
        privateKey);

      newToken.setTimestamp(methodIdentifier,createFlowerTimestamp());
      newToken.signTimestamp(methodIdentifier);

      authentificationMap.put(nodeIdentifier, newToken);
    }
  }

  private String getString(KeyPair keyPair) throws IOException {
    PublicKey publicKey = keyPair.getPublic();
    PemObject pemObject = new PemObject("PUBLIC KEY", publicKey.getEncoded());

    StringWriter stringWriter = new StringWriter();
    PemWriter pemWriter = new PemWriter(stringWriter);
    String pem;
    try {
      pemWriter.writeObject(pemObject);
      pemWriter.flush();
      pem = stringWriter.toString();
    } catch (IOException e) {
      throw new RuntimeException(e);
    } finally {
      pemWriter.close();
    }
    return pem;
  }

  /** Returns the mutable gRPC metadata headers associated with an operation. */
  public Metadata getMetadata(Category method) {
    if(!stubMetadata.containsKey(method)) {
      stubMetadata.put(method,new Metadata());
    }
    return stubMetadata.get(method);
  }

  private String createFlowerTimestamp() {
    String zoneOffset = String.valueOf(ZoneId.systemDefault().getRules().getOffset(Instant.now()));
    String time = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss.SSSSSS"));
    return time + zoneOffset;
  }


  /** Adds the message node's timestamp, public key, and signature to its operation headers. */
  public void assignAuthenticationMetadata(Message message){
    assignAuthenticationMetadata(message.category, message.id);
  }

  /** Replaces authentication headers for an operation with the selected node's credentials. */
  public void assignAuthenticationMetadata(Category method, String nodeID){
    var token = authentificationMap.get(nodeID);
    var metadata = stubMetadata.get(method);

    metadata.removeAll(Metadata.Key.of(TIMESTAMP_HEADER, Metadata.ASCII_STRING_MARSHALLER));
    metadata.removeAll(Metadata.Key.of(PUBLIC_KEY_HEADER, Metadata.BINARY_BYTE_MARSHALLER));
    metadata.removeAll(Metadata.Key.of(SIGNATURE_HEADER, Metadata.BINARY_BYTE_MARSHALLER));

    metadata.put(Metadata.Key.of(TIMESTAMP_HEADER, Metadata.ASCII_STRING_MARSHALLER), token.getTimestamp(method));
    metadata.put(Metadata.Key.of(PUBLIC_KEY_HEADER, Metadata.BINARY_BYTE_MARSHALLER), token.getPublicKey());
    metadata.put(Metadata.Key.of(SIGNATURE_HEADER, Metadata.BINARY_BYTE_MARSHALLER), token.getSignature(method));
  }

  /** Per-node public key and signed timestamps, indexed by Flower operation. */
  public class AuthentificationToken {

    private Map<Category,String> timestamps;
    private byte[] public_key;
    private Map<Category,byte[]> signatures;
    private PrivateKey privateKey;

    /** Creates a token from its key, timestamp, and signature state. */
    public AuthentificationToken(
        Map<Category,String> timestamps, byte[] public_key, 
        Map<Category,byte[]> signatures, PrivateKey privateKey) {
        this.timestamps = timestamps;
        this.public_key = public_key;
        this.signatures = signatures;
        this.privateKey = privateKey;
    }

    /** Returns the timestamp most recently signed for an operation. */
    public String getTimestamp(Category method) {
        return timestamps.get(method);
    }

    /** Stores a timestamp for an operation. */
    public void setTimestamp(Category method,String timestamp) {
      timestamps.put(method,timestamp);
    }

    /** Signs the stored timestamp for an operation with this token's private key. */
    public void signTimestamp(Category method) throws NoSuchAlgorithmException, NoSuchProviderException, InvalidKeyException, SignatureException {
      Signature signature = Signature.getInstance(SIGNATURENAME, CRYPTOPROVIDER);
      signature.initSign(privateKey);
      signature.update(timestamps.get(method).getBytes());
      signatures.put(method,signature.sign());
    }

    /** Returns the PEM-encoded public key bytes. */
    public byte[] getPublicKey() {
        return this.public_key;
    }

    /** Returns the signature associated with an operation. */
    public byte[] getSignature(Category method) {
        return signatures.get(method);
    }

    @Override
    public String toString() {
      return timestamps + "\n" + signatures;
    }

  }
}

