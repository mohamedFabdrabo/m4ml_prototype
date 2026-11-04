package org.uni.potsdam.components;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Queue;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.stream.Collectors;

import org.apache.jena.rdf.model.Model;
import org.apache.jena.sparql.core.Var;
import org.apache.jena.sparql.engine.binding.Binding;
import org.apache.jena.sparql.engine.binding.BindingFactory;
import org.apache.jena.sparql.syntax.ElementData;
import org.apache.jena.sparql.syntax.ElementVisitorBase;
import org.apache.jena.sparql.syntax.ElementWalker;
import org.uni.potsdam.rdf.SynonymManager;
import org.apache.jena.graph.NodeFactory;
import org.apache.jena.query.Query;
import org.apache.jena.query.QueryExecution;
import org.apache.jena.query.QueryExecutionFactory;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.query.ResultSet;

/** Base component for processing RDF models and queued SPARQL queries. */
public abstract class RDFProcessor extends AbstractComponent {

  /** Schema.org namespace used in generated dataset metadata queries. */
  public static String SC = "https://schema.org/";
  private static int MESSAGE_CAPACITY = 10;
  private static String attributeQuery = """
    PREFIX sc: <https://schema.org/>
    SELECT ?rawName ?type
    WHERE {
    ?dataset a sc:Dataset .
    ?dataset sc:recordSet/sc:field ?field .
    ?field sc:name ?rawName ;
           sc:dataType ?type .
    }
    """;

  /** Query and metadata tracked while matching a query against RDF models. */
  public class QueryInfo{
    /** Parsed SPARQL query. */
    public Query query;
    /** Identifier used to correlate this query across components. */
    public String id;
    /** Time at which the query was registered. */
    public Instant creationTime;
    public HashMap<String,Integer> rootHashCodeMap = new HashMap<>();
    QueryInfo(Query query,String id,Instant creationTime) {
      this.query = query;
      this.id = id;
      this.creationTime = creationTime;
    }
  }

  /** Bounded queue of queries awaiting processing. */
  public BlockingQueue<QueryInfo> queryQueue;
  /** Maximum lifetime permitted for a query. */
  public Duration maxTTL;

  /**
   * Creates an RDF processor for the given broker and query lifetime.
   * @param hostRBMQ RabbitMQ broker hostname
   * @param portRBMQ RabbitMQ broker port
   * @param maxTTL maximum lifetime of queries
   */
  public RDFProcessor(String hostRBMQ,int portRBMQ,Duration maxTTL) {
    super(hostRBMQ,portRBMQ);
    queryQueue = new ArrayBlockingQueue<>(MESSAGE_CAPACITY);
    this.maxTTL = maxTTL;
  }

  /**
   * Executes a SELECT query and collects each result's {@code val} binding.
   * @param info query information containing the SPARQL query
   * @param model RDF model to query
   * @return identifiers returned by the query
   */
  public Queue<String> applyQuery(QueryInfo info,Model model) {
    Queue<String> result = new ArrayDeque<>();
    try(QueryExecution qexec = QueryExecutionFactory.create(info.query,model)) {
      ResultSet set =  qexec.execSelect();
      while(set.hasNext()) {
        result.add(set.next().get("val").toString());
      }
    } catch(Exception e) {
      log.error(e.getCause().toString());
    }
    return result;
  }

  /** Adds synonym bindings to inline SPARQL data elements when synonym roots change. */
  public void embedSynonyms(QueryInfo info,SynonymManager synonymManager) {

    ElementWalker.walk(info.query.getQueryPattern(), new ElementVisitorBase() {
      @Override
      public void visit(ElementData el) {

        // 1. Ensure the variables match
        Var varRaw = Var.alloc("rawName");
        Var varCanonical = Var.alloc("canonicalName");
        List<Binding> bindings = el.getRows();
        Set<String> attributes = bindings.stream().map(binding -> binding.get("rawName").getLiteralLexicalForm()).collect(Collectors.toSet());
        for (String attribute : attributes) {
          String root = synonymManager.processIncomingString(attribute);
          if(!info.rootHashCodeMap.containsKey(root)) {
            info.rootHashCodeMap.put(root,0);
          }
          if(info.rootHashCodeMap.get(root) != synonymManager.rootChangeMap.get(root)) {
            List<String> synonyms = synonymManager.getSynonymsForTerm(root);
            for(String synonym : synonyms) {
              if(!attributes.contains(synonym)) {
                bindings.add( BindingFactory.binding(
                  varRaw, NodeFactory.createLiteralString(synonym),
                  varCanonical, NodeFactory.createLiteralString(attribute)
                ));
              }
            }
            info.rootHashCodeMap.put(root,synonymManager.rootChangeMap.get(root));
          }
        }
      }
    });
  }

  /**
   * Extracts Schema.org field names from a Croissant dataset model.
   * @param model RDF model to inspect
   * @return distinct field names found in the model
   */
  public Set<String> extractAttributes(Model model) {
    Set<String> attributesList = new HashSet<>();
    Query query = QueryFactory.create(attributeQuery);
    try (QueryExecution qexec = QueryExecutionFactory.create(query, model)) {
      qexec.execSelect()
        .forEachRemaining(
          soln -> attributesList.add(soln.get("rawName").toString())
        );
    }
    return attributesList;
  }

}
