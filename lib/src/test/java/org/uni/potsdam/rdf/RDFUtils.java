package org.uni.potsdam.rdf;

import java.io.InputStream;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.Map.Entry;

import org.apache.jena.query.Query;
import org.apache.jena.query.QueryExecution;
import org.apache.jena.query.QueryExecutionFactory;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.rdf.model.*;
import org.apache.jena.riot.Lang;
import org.apache.jena.riot.RDFDataMgr;

public class RDFUtils {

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
  private RDFUtils() {}

  public static void readAndAssign(Model model, String name,Lang lang) {
    InputStream in = RDFDataMgr.open(name);
    model.read(in,null,lang.getName());
  }

  public static Set<String> extractAttributes(Model model) {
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

  public static Set<Entry<String,String>> extractAttributesAndTypes(Model model) {
    Map<String,String> attributesMap = new HashMap<>();
    Query query = QueryFactory.create(attributeQuery);
    try (QueryExecution qexec = QueryExecutionFactory.create(query, model)) {
      qexec.execSelect()
        .forEachRemaining(
          soln -> attributesMap.put(soln.get("rawName").toString(),
            soln.get("type").toString())
        );
    }
    return attributesMap.entrySet();
  }

}
