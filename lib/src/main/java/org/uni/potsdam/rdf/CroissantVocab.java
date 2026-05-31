package org.uni.potsdam.rdf;
import org.apache.jena.rdf.model.*;

public class CroissantVocab {
  public static final String CR = "http://mlcommons.org/croissant/";
  public static final String SC = "https://schema.org/";

  // Resources
  public static final Resource RecordSet = ResourceFactory.createResource(CR + "RecordSet");
  public static final Resource Field = ResourceFactory.createResource(CR + "Field");
  public static final Resource FileObject = ResourceFactory.createResource(CR + "FileObject");
  public static final Resource Dataset = ResourceFactory.createResource(SC + "Dataset");
  public static final Resource Text = ResourceFactory.createResource(SC + "Text");
  public static final Resource Integer = ResourceFactory.createResource(SC + "Integer");
  public static final Resource Float = ResourceFactory.createResource(SC + "Float");
  public static final Resource Boolean = ResourceFactory.createResource(SC + "Boolean");
  public static final Resource DateTime = ResourceFactory.createResource(SC + "DateTime");
  public static final Resource ImageObject = ResourceFactory.createResource(SC + "ImageObject");
  public static final Resource AudioObject = ResourceFactory.createResource(SC + "AudioObject");
  public static final Resource FileSet = ResourceFactory.createResource(CR + "FileSet");
  public static final Resource URL = ResourceFactory.createResource(SC + "URL");
  public static final Resource CategoryCode = ResourceFactory.createResource(SC + "CategoryCode");

  // Properties
  public static final Property itemCount = ResourceFactory.createProperty(SC + "itemCount");
  public static final Property identifier = ResourceFactory.createProperty(SC + "identifier");
  public static final Property codeValue = ResourceFactory.createProperty(SC + "codeValue");
  public static final Property enumeration = ResourceFactory.createProperty(SC + "enumeration");
  public static final Property fileObject = ResourceFactory.createProperty(CR + "fileObject");
  public static final Property sampleSize = ResourceFactory.createProperty(SC + "sampleSize");
  public static final Property description = ResourceFactory.createProperty(SC + "description");
  public static final Property name = ResourceFactory.createProperty(SC + "name");
  public static final Property recordSet = ResourceFactory.createProperty(CR + "recordSet");
  public static final Property field = ResourceFactory.createProperty(SC + "field");
  public static final Property dataType = ResourceFactory.createProperty(SC + "dataType");
  public static final Property extract = ResourceFactory.createProperty(SC + "extract");
  public static final Property column = ResourceFactory.createProperty(SC + "column");
  public static final Property source = ResourceFactory.createProperty(SC + "source");
  public static final Property conformsTo = ResourceFactory.createProperty(SC + "conformsTo");
  public static final Property version = ResourceFactory.createProperty(SC + "version");
  public static final Property citation = ResourceFactory.createProperty(SC + "citation");
  public static final Property datePublished = ResourceFactory.createProperty(SC + "datePublished");
  public static final Property includes = ResourceFactory.createProperty(CR + "includes"); 
  public static final Property dataBiases = ResourceFactory.createProperty(CR + "dataBiases");
  public static final Property creator = ResourceFactory.createProperty(SC + "creator");
  public static final Property keywords = ResourceFactory.createProperty(SC + "keywords");
  public static final Property license = ResourceFactory.createProperty(SC + "license");
  public static final Property personalSensitiveInformation = ResourceFactory.createProperty(CR + "personalSensitiveInformation");
  public static final Property dataCollection = ResourceFactory.createProperty(CR + "dataCollection");
  public static final Property dateModified = ResourceFactory.createProperty(SC + "dateModified");
  public static final Property dateCreated = ResourceFactory.createProperty(SC + "dateCreated");
  public static final Property contentSize = ResourceFactory.createProperty(SC + "contentSize");
  public static final Property softwareRequirements = ResourceFactory.createProperty(SC + "softwareRequirements");
  public static final Resource SoftwareApplication = ResourceFactory.createResource(SC + "SoftwareApplication");
  public static final Property softwareVersion = ResourceFactory.createProperty(SC + "softwareVersion");
  public static final Property contentUrl = ResourceFactory.createProperty(SC + "contentUrl");
  public static final Property encodingFormat = ResourceFactory.createProperty(SC + "encodingFormat");
  public static final Property distribution = ResourceFactory.createProperty(SC + "distribution");


}
