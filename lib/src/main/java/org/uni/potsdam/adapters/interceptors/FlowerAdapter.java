package org.uni.potsdam.adapters.interceptors;

import java.util.regex.Matcher;
import java.util.regex.Pattern;


public interface FlowerAdapter {

  /***
   *  Define the base as well as the ascii starting point - only chars between a-z - for the modified Euclidean algorithm and Horner's method.
   */
  public static final long BASE = 26;
  public static final long ASCIISTARTINGPOINT = 97;

    /***
   * Define the gRPC metadata field names which are used exactly like in flower.
   */
  public static final String TIMESTAMP_HEADER = "flwr-timestamp";
  public static final String PUBLIC_KEY_HEADER = "flwr-public-key-bin";
  public static final String SIGNATURE_HEADER = "flwr-signature-bin";

  /***
   * Define the cryptographic algorithms which are used exactly like in flower.
   */
  public static final String CRYPTOALGORITHM = "EC";
  public static final String CRYPTOPROVIDER = "BCFIPS";
  public static final String CURVENAME = "secp384r1";
  public static final String SIGNATURENAME = "SHA256withECDSA";

  /***
   *  Define the interval for pulls and heartbeats which are used exactly like in flower.
   */
  public static final double HEARTBEATINTERVAL = 30.0;
  public static final long PULLMESSAGESINTERVAL = 3;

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
