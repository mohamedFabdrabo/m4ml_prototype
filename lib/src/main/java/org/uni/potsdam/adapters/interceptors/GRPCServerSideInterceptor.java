package org.uni.potsdam.adapters.interceptors;

import io.grpc.Metadata;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;

import org.bouncycastle.jcajce.provider.BouncyCastleFipsProvider;
import org.bouncycastle.util.io.pem.PemObject;
import org.bouncycastle.util.io.pem.PemReader;

import java.nio.charset.Charset;

import javax.naming.AuthenticationException;
import java.io.IOException;
import java.io.StringReader;
import java.security.*;
import java.security.spec.*;
import java.util.Arrays;

/** Validates Flower public-key consistency and request timestamp signatures on the server. */
public class GRPCServerSideInterceptor implements ServerInterceptor,FlowerAdapter {

        /**Define the two variables which will be used to compare public keys from the same client between different requests.*/
    /** Public key bytes first received from the calling node. */
        public byte[] public_keyRaw;
    /** Parsed public key used to verify authentication signatures. */
        public PublicKey pubKey;

        /**
         * The function interceptCall contains the relevant modifications.
        * The public key as well as the signature will be tested in terms of correctness.
        * @param serverCall pending server call
        * @param metadata request metadata containing authentication fields
        * @param next handler invoked after authentication succeeds
        * @param <ReqT> request message type
        * @param <RespT> response message type
        * @return listener for the authenticated server call
        */
        @Override
        public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
                ServerCall<ReqT, RespT> serverCall, Metadata metadata, ServerCallHandler<ReqT, RespT> next) {

            try {
                checkPublicKey(metadata.get(Metadata.Key.of(PUBLIC_KEY_HEADER, Metadata.BINARY_BYTE_MARSHALLER)));
            } catch (NoSuchAlgorithmException | NoSuchProviderException | InvalidKeySpecException | IOException e) {
                throw new RuntimeException(e);
            }

            String timestamp = metadata.get(Metadata.Key.of(TIMESTAMP_HEADER, Metadata.ASCII_STRING_MARSHALLER));
            byte[] signature = metadata.get(Metadata.Key.of(SIGNATURE_HEADER, Metadata.BINARY_BYTE_MARSHALLER));

            try {
                checkAuthenticationData(timestamp, signature);
            } catch (NoSuchAlgorithmException | NoSuchProviderException | SignatureException | InvalidKeyException e) {
                throw new RuntimeException(e);
            }

            return next.startCall(serverCall, metadata);
        }

        /**
         * The function checkPublicKey, extracts the public_key if it was never received before or compares it with the already saved public_key similar to flower.
         */
        private void checkPublicKey(byte[] publicKey) throws NoSuchAlgorithmException, NoSuchProviderException, InvalidKeySpecException, IOException {
            if (public_keyRaw == null){
                public_keyRaw = publicKey;

                /**Add Bouncy Castle as a provider.*/
                Security.addProvider(new BouncyCastleFipsProvider());

                /**Extract the public key of the SuperNode.*/
                KeyFactory factory = KeyFactory.getInstance(CRYPTOALGORITHM, CRYPTOPROVIDER);
                String pemString = new String(publicKey, Charset.defaultCharset());
                PemReader pemReader = new PemReader(new StringReader(pemString));
                PemObject pemObject = pemReader.readPemObject();
                byte[] content = pemObject.getContent();
                X509EncodedKeySpec encodedKeySpec = new X509EncodedKeySpec(content);
                pubKey = factory.generatePublic(encodedKeySpec);
            }else{
                /**Compare the already received public key with the one from the new message.*/
                if(!Arrays.equals(public_keyRaw, publicKey)){
                    try {
                        throw new AuthenticationException();
                    } catch (AuthenticationException e) {
                        throw new RuntimeException(e);
                    }
                }
            }
        }

        /**
        * The function checkAuthenticationData, determines if the given signature is valid with the given original message - timestamp - and the public key of the SuperNode.
         */
        private void checkAuthenticationData(String timestamp, byte[] signed) throws NoSuchAlgorithmException, NoSuchProviderException, SignatureException, InvalidKeyException {
            Signature signature = Signature.getInstance(SIGNATURENAME, CRYPTOPROVIDER);
            signature.initVerify(pubKey);
            signature.update(timestamp.getBytes());
            if (!signature.verify(signed)) {
                try {
                    throw new AuthenticationException();
                } catch (AuthenticationException e) {
                    throw new RuntimeException(e);
                }
            }
        }

}
