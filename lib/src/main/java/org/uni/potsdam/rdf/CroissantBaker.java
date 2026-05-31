package org.uni.potsdam.rdf;

import java.io.ByteArrayOutputStream;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.util.List;

import org.apache.jena.datatypes.xsd.XSDDatatype;

import org.apache.jena.rdf.model.*;
import org.apache.jena.riot.Lang;
import org.apache.jena.riot.RDFDataMgr;
import org.apache.jena.vocabulary.RDF;

/**
 * A builder class for creating MLCommons Croissant (v1.0) metadata.
 * It follows the Schema.org and Croissant vocabularies to describe datasets,
 * logical record sets, and their mapping to physical data sources.
 */
public class CroissantBaker {
  public final Model model;
  private final Resource dataset;

  /**
   * Initializes a new Croissant Dataset.
   * @param datasetName The human-readable name of the dataset.
   */
  public CroissantBaker(String datasetName) {
      this.model = ModelFactory.createDefaultModel();

      model.setNsPrefix("sc", CroissantVocab.SC);
      model.setNsPrefix("cr", CroissantVocab.CR);

      this.dataset = model.createResource()
        .addProperty(RDF.type, CroissantVocab.Dataset)
        .addProperty(CroissantVocab.name,datasetName)
        .addProperty(CroissantVocab.conformsTo, "http://mlcommons.org/croissant/1.0");
  }

  public CroissantBaker(Model existingModel) {
    this.model = existingModel;
    Resource datasetRes = model.listResourcesWithProperty(RDF.type, CroissantVocab.Dataset)
      .nextOptional()
      .orElse(null);

    if (datasetRes == null) {
      this.dataset = model.createResource()
        .addProperty(RDF.type, CroissantVocab.Dataset)
        .addProperty(CroissantVocab.conformsTo, "http://mlcommons.org/croissant/1.0");
    } else {
      this.dataset = datasetRes;
    }
  }

  /**
   * Defines a logical grouping of data, such as a "train" or "test" split.
   * @param name The unique identifier for this set (e.g., "validation_split").
   * @param description A brief explanation of what these records represent.
   * @param size The number of samples/rows in this set (optional).
   * @return A Resource representing the RecordSet to be used in {@link #addField}.
   */
  public Resource addRecordSet(String name, String description,Long size) {
    Resource rs = model.createResource()
      .addProperty(RDF.type,CroissantVocab.RecordSet)
      .addProperty(CroissantVocab.name,name)
      .addProperty(CroissantVocab.description, description);

    if(size != null) {
      rs.addLiteral(CroissantVocab.sampleSize, size);
    }

    dataset.addProperty(CroissantVocab.recordSet, rs);
    return rs;
  }

  /**
   * Describes a physical data source (file, API, or stream).
   * @param name A descriptive name for the source (e.g., "Raw_CSV_File").
   * @param url The location of the data (e.g., "amqp://queue_id").
   * @param format The MIME type of the data (e.g., "text/csv", "application/json").
   * @param size The file size or content length (optional, e.g., "1.2 MB").
   * @return A Resource representing the distribution/fileObject.
   */
  public Resource addDistribution(String name, String url, String format, String size) {
    Resource dist = model.createResource();

    dist.addProperty(RDF.type, CroissantVocab.FileObject)
      .addProperty(CroissantVocab.name, name)
      .addProperty(CroissantVocab.contentUrl, url)
      .addProperty(CroissantVocab.encodingFormat, format);

    if (size != null) dist.addProperty(CroissantVocab.contentSize, size);

    dataset.addProperty(CroissantVocab.distribution, dist);
    return dist;
  }

   /**
   * Maps a logical field (ML feature) to a specific column/key in a raw data source.
   * @param recordSet The parent RecordSet (from {@link #addRecordSet}).
   * @param name The field's attribute name or alias.
   * @param dataType The Schema.org Resource type (e.g., {@link CroissantVocab#Float}).
   * @param sourceKey The exact column name or JSON key in the raw data (e.g., "age_col").
   * @param sourceRef The physical source containing this field (optional).
   */
   public Resource addField(Resource recordSet, String name, Resource dataType, String sourceKey, Resource sourceRef,String description) {
    Resource sourceNode = model.createResource();

    if (sourceRef != null) {
      sourceNode.addProperty(CroissantVocab.fileObject, sourceRef);
    }

    if(description != null) {
      sourceNode.addProperty(CroissantVocab.description, description);
    }

    sourceNode.addProperty(CroissantVocab.extract,
      model.createResource().addProperty(CroissantVocab.column, sourceKey));

    Resource fieldNode = model.createResource()
      .addProperty(RDF.type,CroissantVocab.Field)
      .addProperty(CroissantVocab.name, name)
      .addProperty(CroissantVocab.dataType, dataType)
      .addProperty(CroissantVocab.source, sourceNode);

    recordSet.addProperty(CroissantVocab.field, fieldNode);
    return fieldNode;
  }

  public void setLastModified(ZonedDateTime dateTime) {
    if (dateTime == null) return;
    String isoDate = dateTime.format(DateTimeFormatter.ISO_INSTANT);

    dataset.addProperty(
      CroissantVocab.dateModified,
      model.createTypedLiteral(isoDate, XSDDatatype.XSDdateTime)
    );
  }

  /**
   * Records a software dependency required to use or reproduce the dataset.
   * @param name The library name (e.g., "torch", "scikit-learn").
   * @param version The version constraint (e.g., "2.3.1").
   * @param pypiUrl The direct link to the package repository (optional).
   * @return A Resource representing the SoftwareApplication.
   */
  public Resource addStructuredDependency(String name, String version, String pypiUrl) {
    Resource dep = model.createResource()
      .addProperty(RDF.type, CroissantVocab.SoftwareApplication)
      .addProperty(CroissantVocab.name, name)
      .addProperty(CroissantVocab.softwareVersion, version);

    if (pypiUrl != null && !pypiUrl.isEmpty()) {
      dep.addProperty(CroissantVocab.contentUrl, model.createResource(pypiUrl));
    }
    dataset.addProperty(CroissantVocab.softwareRequirements, dep);
    return dep;
  }
  /**
   * Adds a set of human-readable labels to a field.
   * @param field The field resource (e.g., the label field).
   * @param labels An array of labels in order (0="airplane", 1="automobile", etc.).
   */
  public Resource createLabelEnumeration(String label,int value,Long size) {
    Resource enumValue = model.createResource()
      .addProperty(RDF.type, CroissantVocab.CategoryCode)
      .addProperty(CroissantVocab.name, label)
      .addProperty(CroissantVocab.codeValue,model.createTypedLiteral(value));

    if(size != null) {
      enumValue.addLiteral(CroissantVocab.sampleSize, size);
    }
    
    return enumValue;
  }

  /**
   * Adds a unique identifier to the dataset metadata.
   * @param id The string representation of the ID (e.g., a DOI or local UUID).
   */
  public void setIdentifier(String id) {
    dataset.removeAll(CroissantVocab.identifier);
    dataset.addProperty(
      CroissantVocab.identifier,
      id
    );
  }

  public void addKeywordsToField(Resource fieldResource, List<String> keywords) {
    for (String keyword : keywords) {
      fieldResource.addProperty(CroissantVocab.keywords,keyword);
    }
  }

  public byte[] serialize() {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    RDFDataMgr.write(out, model, Lang.TTL);
    return out.toByteArray();
  }
}
