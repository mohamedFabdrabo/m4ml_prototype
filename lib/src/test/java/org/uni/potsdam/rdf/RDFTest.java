package org.uni.potsdam.rdf;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import org.apache.jena.query.Query;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.rdf.model.*;
import org.apache.jena.riot.Lang;
import static org.uni.potsdam.rdf.RDFUtils.*;
class RDFTest {

  /**
   * Test merging graphs
   **/
  @Test
  public void test1() {
    String[] modelNames = new String[] {
      "resources/rdf/dataset.ttl", 
      "resources/rdf/vc-db-1.ttl",
    };
    String mergeModelName = "resources/rdf/big.ttl";
    assertTrue(Files.exists(Path.of(mergeModelName)));

    Model[] models = new Model[modelNames.length];
    for (int i = 0; i < modelNames.length; i++) {
      assertTrue(Files.exists(Path.of(modelNames[i])));
      models[i] = ModelFactory.createDefaultModel();
      readAndAssign(models[i], modelNames[i],Lang.TTL);
    }
    Model merge = ModelFactory.createDefaultModel();
    readAndAssign(merge, mergeModelName,Lang.TTL);
    var test = ModelFactory.createDefaultModel();
    for( Model model : models) {
      test.add(model);
    }
    assertTrue(merge.isIsomorphicWith(merge));

  }

  /**
   * Test extracting only the attributes out of an RDF graph
   **/
  @Test
  public void test2() {
    String croissantExample = "resources/rdf/test.json";
    assertTrue(Files.exists(Path.of(croissantExample)));
    var attributes = new HashSet<String>(List.of(
        "years",
        "first name"
      ));

    Model model = ModelFactory.createDefaultModel();
    readAndAssign(model, croissantExample,Lang.JSONLD11);

    Set<String> listTest = RDFUtils.extractAttributes(model);
    assertEquals(attributes,new HashSet<String>(listTest));

  }

}
