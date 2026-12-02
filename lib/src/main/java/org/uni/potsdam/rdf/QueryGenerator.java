package org.uni.potsdam.rdf;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

import org.uni.potsdam.protobuf.FieldProto;
import org.uni.potsdam.protobuf.QueryGeneratorProto;
import org.uni.potsdam.protobuf.RecordSetProto;
import org.uni.potsdam.protobuf.StringListProto;

/** Builds SPARQL discovery queries and serializes their criteria with Protocol Buffers. */
public class QueryGenerator implements Serializable {

  record Field(String name,String dataType,String description,List<HashSet<String>> labels){}
  record RecordSet(HashSet<Field> fields,Long size){}
  record SoftwareReq(String version,int order){}

  private final Long minDatasetSize;
  private final String minDate;
  private final Map<String,RecordSet> records = new HashMap<>();
  private final Map<String,SoftwareReq> dependencies = new HashMap<>();
  private final Map<String,HashSet<String>> synonyms = new HashMap<>();
  private final Map<String,HashSet<String>> keywords = new HashMap<>();
  private final Map<String,Integer> labelCounts = new HashMap<>();

  /** Adds a value to a set associated with a key in the supplied map. */
  public void update(Map<String,HashSet<String>> map,String fieldName,String synonym) {
    if(!map.containsKey(fieldName)) {
      map.put(fieldName,new HashSet<>());
    }
    map.get(fieldName).add(synonym);
  }

  /** Adds a synonym for a record-field key such as {@code train:label}. */
  public void addSynonym(String fieldName,String synonym) {
    update(synonyms,fieldName,synonym);
  }

  /** Requires a field to contain the specified keyword. */
  public void addKeyword(String name,String keyword) {
    update(keywords,name,keyword);
  }

  /** Sets the minimum item count required for a field. */
  public void addLabelCounts(String fieldName,int count) {
    labelCounts.put(fieldName,count);
  }

  /** Creates a query generator without global dataset size or date constraints. */
  public QueryGenerator() {
    this(null,null);
  }

  /**
   * @param minDatasetSize Optional: minimum size in bytes/units.
   * @param minDate Optional: find datasets modified AFTER this date (ISO format).
   */
  /**
   * Creates a query generator with optional global dataset constraints.
   * @param minDatasetSize minimum dataset distribution size, or {@code null}
   * @param minDate minimum modification date in ISO date-time format, or {@code null}
   * @throws IllegalArgumentException if {@code minDate} is not an accepted ISO date-time
   */
  public QueryGenerator(Long minDatasetSize,String minDate) {
    if (minDate != null) {
      validateIsoDate(minDate);
    }
    this.minDatasetSize = minDatasetSize;
    this.minDate = minDate;
  }

  /** Adds a software dependency requirement. */
  public QueryGenerator withDependencies(String name,String version,int order) {
    dependencies.put(name, new SoftwareReq(version,order));
    return this;
  }

  /**
   * Adds a record-set requirement if it is not already present.
   * @param recordName record-set name
   * @param size minimum sample size, or {@code null} for no size constraint
   * @return this generator for method chaining
   */
  public QueryGenerator withRecord(String recordName,Long size) {
    Objects.requireNonNull(recordName);
    if(!records.keySet().contains(recordName)) {
      records.put(recordName,new RecordSet(new HashSet<Field>(),size));
    }
    return this;
  }

  /**
   * Adds a field requirement to a record set.
   * @param recordName record-set name
   * @param name field name
   * @param dataType IRI of the required field data type
   * @param labels optional sets of acceptable label values
   * @param description optional required source-description text
   * @return this generator for method chaining
   */
  public QueryGenerator withField(String recordName,String name,String dataType,List<HashSet<String>> labels,String description) {
    Objects.requireNonNull(dataType);
    Objects.requireNonNull(recordName);
    Objects.requireNonNull(name);
    withRecord(recordName,null);
    records.get(recordName).fields().add(new Field(name,dataType,description,labels));
    return this;
  }

  /**
   * Builds the SPARQL query represented by the current criteria.
   * @param findColumns whether to select matching column names instead of dataset identifiers
   * @return SPARQL query text
   */
  public String build(boolean findColumns) {
    StringBuilder sparql = new StringBuilder(2048);
    sparql.append("PREFIX sc: <").append(CroissantVocab.SC).append(">\n")
          .append("PREFIX cr: <").append(CroissantVocab.CR).append(">\n")
          .append("PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n\n");

    // 1. SELECT Clause - include discovery variables
    if(findColumns) {
      sparql.append("SELECT DISTINCT ");
      for (RecordSet rs : records.values()) {
          for (Field f : rs.fields()) {
              sparql.append("?col_").append(f.name().replaceAll("[^a-zA-Z0-9]", "_")).append(" ");
          }
      }
    } else {
      sparql.append("SELECT DISTINCT ?val ");
    }
    sparql.append("\nWHERE {\n")
          .append("  ?dataset a sc:Dataset ;\n")
          .append("           sc:identifier ?val .\n");

    // 3. Global Distribution Filters
    if (minDatasetSize != null) {
        sparql.append("  ?dataset sc:distribution ?dist .\n")
              .append("  ?dist sc:contentSize ?size .\n")
              .append("  FILTER(xsd:decimal(?size) >= ").append(minDatasetSize).append(")\n\n");
    }

    if (minDate != null) {
        validateIsoDate(minDate);
        sparql.append("  ?dataset sc:dateModified ?date .\n")
              .append("  FILTER(?date >= \"").append(minDate).append("\"^^xsd:dateTime)\n\n");
    }

    // 4. RecordSet and Field Logic
    int rsCounter = 0;
    for (Map.Entry<String, RecordSet> entry : records.entrySet()) {
        String rsVar = "?rs_" + rsCounter++;
        sparql.append("\n  ?dataset cr:recordSet ").append(rsVar).append(" .\n")
              .append("  ").append(rsVar).append(" a cr:RecordSet .\n");

        var size = entry.getValue().size();
        if( size != null) {
          sparql.append("  ")
            .append(rsVar).append(" sc:sampleSize ?size .\n")
                .append("  FILTER(?size >= ").append(size).append(")\n");
        }

        for (Field field : entry.getValue().fields()) {
            String safeName = field.name().replaceAll("[^a-zA-Z0-9]", "_");
            String fieldVar = "?field_" + safeName;
            String fieldVarName = "?col_" + safeName;

            // 2. Structural Logic
            sparql.append("  ").append(rsVar).append(" sc:field ").append(fieldVar).append(" .\n")
                  .append("  ").append(fieldVar).append(" sc:dataType <").append(field.dataType()).append("> ;\n")
                  .append("              sc:name ").append(fieldVarName).append(" .\n");

            // 3. Synonym VALUES block
            sparql.append("  VALUES ").append(fieldVarName).append(" { \"").append(field.name()).append("\" ");
            String name = entry.getKey()+":"+field.name;
            if(synonyms.containsKey(name)) {
                for(String syn : synonyms.get(name)) {
                    sparql.append("\"").append(syn).append("\" ");
                }
            }
            sparql.append("}\n\n");

            if(field.description != null) {
              sparql.append("  ").append(fieldVar).append(" sc:source/sc:description ?d_").append(safeName).append(" .\n");
              sparql.append("  FILTER(CONTAINS(?d_")

              .append(safeName).append(", ")
              .append("\"")
              .append(field.description)
              .append("\" ")
              .append("))\n\n");
            }

            if (keywords.containsKey(name)){
              sparql.append("  VALUES ?k_").append(safeName).append(" { ");
              for (String k : keywords.get(name)) {
                sparql.append("\"").append(k).append("\" ");
              }
              sparql.append("}\n")
                  .append("  ").append(fieldVar).append(" sc:keywords ?k_").append(safeName).append(" .\n\n");
            }

            if (labelCounts.containsKey(name)){
              sparql.append("  ").append(fieldVar).append(" sc:itemCount ?count .\n")
                  .append("  FILTER(?count >= ")
                  .append(labelCounts.get(name))
                  .append(")\n\n");
            }

            // 4. Label Content Logic
            if ( field.labels() != null) {
                for (Set<String> labelSyns : field.labels()) {
                    sparql.append("  FILTER EXISTS {\n")
                          .append("    ").append(fieldVar).append(" sc:enumeration/sc:name ?syn .\n")
                          .append("    VALUES ?syn { ");
                    for (String s : labelSyns) {
                        sparql.append("\"").append(s).append("\" ");
                    }
                    sparql.append("}\n  }\n");
                }
            }
        }
    }
    sparql.append("}\n");
    if(!findColumns) {
      sparql.append("GROUP BY ?val");
    }
    return sparql.toString();
  }

  private void validateIsoDate(String date) {
    try {
      java.time.ZonedDateTime.parse(date, java.time.format.DateTimeFormatter.ISO_ZONED_DATE_TIME);
    } catch (java.time.format.DateTimeParseException e) {
      try {
        java.time.LocalDateTime.parse(date, java.time.format.DateTimeFormatter.ISO_LOCAL_DATE_TIME);
      } catch (java.time.format.DateTimeParseException e2) {
        throw new IllegalArgumentException("Invalid ISO date format: " + date + ". Expected yyyy-MM-ddTHH:mm:ssZ");
      }
    }
  }

  /**
   * Serializes query criteria to the Protocol Buffer wire format.
   * @return serialized query criteria
   */
  public byte[] serializeToProtobuf() {
    QueryGeneratorProto.Builder builder = QueryGeneratorProto.newBuilder();

    if (minDatasetSize != null) builder.setMinDatasetSize(minDatasetSize);
    if (minDate != null) builder.setMinDate(minDate);

    synonyms.forEach((key, set) -> {
        builder.putSynonyms(key, StringListProto.newBuilder().addAllValues(set).build());
    });

    records.forEach((key, rs) -> {
        RecordSetProto.Builder rsBuilder = RecordSetProto.newBuilder();
        if (rs.size() != null) rsBuilder.setSize(rs.size());

        for (Field f : rs.fields()) {
            FieldProto.Builder fBuilder = FieldProto.newBuilder()
                .setName(f.name())
                .setDataType(f.dataType());

            if (f.description() != null) fBuilder.setDescription(f.description());

            if (f.labels() != null) {
                f.labels().forEach(labelSet ->
                    fBuilder.addLabels(StringListProto.newBuilder().addAllValues(labelSet).build())
                );
            }
            rsBuilder.addFields(fBuilder.build());
        }
        builder.putRecords(key, rsBuilder.build());
    });

    return builder.build().toByteArray();
  }

  /**
   * Reconstructs query criteria from Protocol Buffer data.
   * @param binaryData serialized query criteria
   * @return reconstructed query generator
   * @throws Exception if the data is invalid or contains invalid criteria
   */
  public static QueryGenerator fromProtobuf(byte[] binaryData) throws Exception {
    QueryGeneratorProto proto = QueryGeneratorProto.parseFrom(binaryData);

    Long size = proto.hasMinDatasetSize() ? proto.getMinDatasetSize() : null;
    String date = proto.hasMinDate() ? proto.getMinDate() : null;

    QueryGenerator generator = new QueryGenerator(size, date);

    proto.getSynonymsMap().forEach((fieldName, listProto) -> {
        for (String syn : listProto.getValuesList()) {
            generator.addSynonym(fieldName, syn);
        }
    });

    proto.getKeywordsMap().forEach((fieldName, listProto) -> {
        for (String k : listProto.getValuesList()) {
            generator.addKeyword(fieldName, k);
        }
    });

    proto.getLabelCountsMap().forEach(generator::addLabelCounts);

    proto.getRecordsMap().forEach((recordName, rsProto) -> {
        Long rsSize = rsProto.hasSize() ? rsProto.getSize() : null;
        generator.withRecord(recordName, rsSize);

        for (FieldProto fProto : rsProto.getFieldsList()) {
            List<HashSet<String>> labels = new ArrayList<>();
            for (StringListProto labelList : fProto.getLabelsList()) {
                labels.add(new HashSet<>(labelList.getValuesList()));
            }

            generator.withField(
                recordName,
                fProto.getName(),
                fProto.getDataType(),
                labels,
                fProto.hasDescription() ? fProto.getDescription() : null
            );
        }
    });

    return generator;
  }

}
