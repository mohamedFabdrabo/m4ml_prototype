package org.uni.potsdam.adapters.interceptors;

import java.util.regex.Matcher;
import java.util.regex.Pattern;


/** Shared protocol constants and identifier conversion used by Flower adapters. */
public interface FlowerAdapter {

  /***
   *  Define the base as well as the ascii starting point - only chars between a-z - for the modified Euclidean algorithm and Horner's method.
   */
  /** Base used by the Flower string-to-identifier conversion. */
  public static final long BASE = 26;
  /** ASCII value of lowercase {@code a}, the first accepted identifier character. */
  public static final long ASCIISTARTINGPOINT = 97;

    /***
   * Define the gRPC metadata field names which are used exactly like in flower.
   */
  /** gRPC metadata header carrying the authentication timestamp. */
  public static final String TIMESTAMP_HEADER = "flwr-timestamp";
  /** gRPC metadata header carrying the public key bytes. */
  public static final String PUBLIC_KEY_HEADER = "flwr-public-key-bin";
  /** gRPC metadata header carrying the signature bytes. */
  public static final String SIGNATURE_HEADER = "flwr-signature-bin";

  /***
   * Define the cryptographic algorithms which are used exactly like in flower.
   */
  /** Key-pair algorithm used for node authentication. */
  public static final String CRYPTOALGORITHM = "EC";
  /** Cryptographic provider used for Flower authentication. */
  public static final String CRYPTOPROVIDER = "BCFIPS";
  /** Elliptic curve used to generate node key pairs. */
  public static final String CURVENAME = "secp384r1";
  /** Signature algorithm used to sign authentication timestamps. */
  public static final String SIGNATURENAME = "SHA256withECDSA";

  /***
   *  Define the interval for pulls and heartbeats which are used exactly like in flower.
   */
  /** Default Flower heartbeat interval in seconds. */
  public static final double HEARTBEATINTERVAL = 30.0;
  /** Default interval between message-pull operations in seconds. */
  public static final long PULLMESSAGESINTERVAL = 3;

  /**
   * Converts a lowercase alphabetic Flower identifier to its base-26 numeric form.
   * @param word identifier containing lowercase ASCII letters
   * @return numeric identifier
   * @throws IllegalArgumentException if {@code word} contains characters outside {@code a-z}
   */
  static public Long convertStringToIdentifier(String word){

      Pattern pattern = Pattern.compile("^[a-z]*$");
      Matcher matcher = pattern.matcher(word);
      boolean matchFound = matcher.find();

      if (!matchFound){
          throw new IllegalArgumentException("Word must only contain letters a-z.");
      }

      long identifier = 0;
      identifier = (word.charAt(0)-ASCIISTARTINGPOINT)*BASE;
      identifier += word.charAt(1)-ASCIISTARTINGPOINT;

      for (int i=2;i<word.length();i++) {
          identifier *= BASE;
          identifier += word.charAt(i)-ASCIISTARTINGPOINT;
      }

      return identifier;
  }
}
