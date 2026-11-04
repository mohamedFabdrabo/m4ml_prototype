package org.uni.potsdam.rdf;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import dev.langchain4j.store.embedding.filter.Filter;
import dev.langchain4j.store.embedding.filter.comparison.IsEqualTo;

import java.io.PrintWriter;
import java.io.StringWriter;
import java.util.HashMap;
import java.util.List;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Groups similar terms using embeddings and retrieves related synonyms. */
public class SynonymManager {

  /** Logger shared by synonym operations. */
  public static final Logger log = LoggerFactory.getLogger(SynonymManager.class);

  int nOfSynonyms;
  private final EmbeddingModel model = new AllMiniLmL6V2QuantizedEmbeddingModel();
  private final EmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
  private double strictness;
  /** Change counters used to detect when synonym bindings need refreshing. */
  public HashMap<String,Integer> rootChangeMap = new HashMap<>();

  /**
   * Creates a synonym manager with a similarity threshold and result limit.
   * @param strictness minimum embedding similarity in the inclusive range [0, 1]
   * @param nOfSynonyms maximum number of synonyms returned for a term
   * @throws IllegalArgumentException if {@code strictness} is outside [0, 1]
   */
  public SynonymManager(double strictness,int nOfSynonyms) {
    if(strictness < 0 || strictness > 1) {
      throw new IllegalArgumentException("strictness out of range [0,1]");
    }
    this.strictness = strictness;
    this.nOfSynonyms = nOfSynonyms;
    log.debug("Similarity strictness : {}",strictness);
  }

  // Adjust strictness threshold for testing - very strict from 0.85 onwards
  /**
   * Adds a term to the embedding store or associates it with a sufficiently similar root.
   * @param input term to process
   * @return the root term representing this term's synonym group
   */
  public String processIncomingString(String input) {
    String normalizedInput = input.trim().toLowerCase();
    Embedding inputEmbedding = model.embed(normalizedInput).content();

    EmbeddingSearchRequest embeddingSearchRequest = EmbeddingSearchRequest.builder()
            .queryEmbedding(inputEmbedding)
            .maxResults(1)
            .build();

    List<EmbeddingMatch<TextSegment>> matches = store.search(embeddingSearchRequest).matches();

    /*
     * Store first unknown term as root and map new synonyms to this root
     */
    if(!matches.isEmpty() && matches.get(0).score() >= strictness) {
      String embedded = matches.get(0).embedded().text();
      String root = matches.get(0).embedded().metadata().getString("root");
      if(!embedded.equals(input)) {
        TextSegment newSynonym = TextSegment.from(input, 
          Metadata.from("root", root)
        );
        store.add(inputEmbedding, newSynonym);
        rootChangeMap.put(root,rootChangeMap.get(root)+input.hashCode());
      }
      return root;
    }
    store.add(inputEmbedding, TextSegment.from(input,
      Metadata.from("root", normalizedInput)
    ));
    rootChangeMap.put(normalizedInput,0);
    return input;
  }

  // Fetch list of n synonyms to embed into RDF query
  /**
   * Finds stored terms associated with a synonym root.
   * @param rootName root term to search
   * @return up to the configured number of matching terms
   */
  public List<String> getSynonymsForTerm(String rootName) {

      Filter rootFilter = new IsEqualTo("root", rootName);
      Embedding rootEmbedding = model.embed(rootName).content();

      EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
              .queryEmbedding(rootEmbedding)
              .filter(rootFilter)
              .maxResults(nOfSynonyms) 
              .build();

      return store.search(request).matches().stream()
        .map(match -> match.embedded().text())
        .toList();
  }

  /**
   * Builds a SPARQL {@code VALUES} block pairing input attributes with their synonyms.
   * @param attributes terms whose synonym pairs should be generated
   * @return SPARQL fragment defining {@code rawName} and {@code canonicalName} pairs
   */
  public String generateSynonymQuery(List<String> attributes) {
    StringWriter out = new StringWriter();
    PrintWriter writer = new PrintWriter(out);
    writer.println("VALUES (?rawName ?canonicalName) {");

    for (String attribute : attributes) {
      for(String synonm : getSynonymsForTerm(processIncomingString(attribute))) {
        writer.printf("(\"%s\" \"%s\")", attribute, synonm);
        writer.println();
      }
    }
    writer.println("}");
    writer.flush();
    return out.toString();
  }
}
