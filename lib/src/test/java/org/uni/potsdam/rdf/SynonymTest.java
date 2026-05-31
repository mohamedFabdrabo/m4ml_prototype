package org.uni.potsdam.rdf;


import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

import java.util.HashSet;
import java.util.List;

import org.junit.jupiter.api.Test;

/**
 * Use embedding model and test strictness threshold for infering similarity between terms.
 **/
public class SynonymTest {

  @Test
  public void synonymTest() {
    assertDoesNotThrow(() -> {
      SynonymManager manager = new SynonymManager(0.80,10);

      // check basic synonym functionality
      manager.processIncomingString("automobile");
      assertEquals("automobile", manager.processIncomingString("car"));
      assertEquals("automobile", manager.processIncomingString("vehicle"));

      manager.processIncomingString("name");
      assertEquals("name", manager.processIncomingString("first name"));
      assertEquals("name", manager.processIncomingString("last name"));
      assertEquals("name", manager.processIncomingString("family name"));

      // !Careful with similarity threshold
      assertEquals( manager.processIncomingString("last name")
          , manager.processIncomingString("family name"));

      assertEquals( manager.processIncomingString("last name")
          , manager.processIncomingString("first name"));

      manager.processIncomingString("years");
      assertEquals("years", manager.processIncomingString("age"));

      // check retrieval of synonyms
      assertEquals(new HashSet<String>(List.of("automobile","car","vehicle")), 
          new HashSet<String>(manager.getSynonymsForTerm("automobile")));

      assertEquals(new HashSet<String>(List.of("name","first name","last name", "family name")), 
          new HashSet<String>(manager.getSynonymsForTerm("name")));

      // check negation
      assertNotEquals( 
          manager.processIncomingString("banana"),
          manager.processIncomingString("first name"));

      assertNotEquals( 
          manager.processIncomingString("vehicle"),
          manager.processIncomingString("name"));

      assertNotEquals( 
          manager.processIncomingString("aple"),
          manager.processIncomingString("automobile"));
    });
  }
}
