package org.uni.potsdam.rdf;
import org.apache.jena.rdf.model.*;

/** Shared RDF resources and properties from the Schema.org and Croissant vocabularies. */
public class CroissantVocab {
  /** Croissant vocabulary namespace. */
  public static final String CR = "http://mlcommons.org/croissant/";
  /** Schema.org vocabulary namespace. */
  public static final String SC = "https://schema.org/";

  // Resources
  /** Croissant record-set class. */
  public static final Resource RecordSet = ResourceFactory.createResource(CR + "RecordSet");
  /** Croissant field class. */
  public static final Resource Field = ResourceFactory.createResource(CR + "Field");
  /** Croissant file-object class. */
  public static final Resource FileObject = ResourceFactory.createResource(CR + "FileObject");
  /** Schema.org dataset class. */
  public static final Resource Dataset = ResourceFactory.createResource(SC + "Dataset");
  /** Schema.org text data type. */
  public static final Resource Text = ResourceFactory.createResource(SC + "Text");
  /** Schema.org integer data type. */
  public static final Resource Integer = ResourceFactory.createResource(SC + "Integer");
  /** Schema.org floating-point data type. */
  public static final Resource Float = ResourceFactory.createResource(SC + "Float");
  /** Schema.org boolean data type. */
  public static final Resource Boolean = ResourceFactory.createResource(SC + "Boolean");
  /** Schema.org date-time data type. */
  public static final Resource DateTime = ResourceFactory.createResource(SC + "DateTime");
  /** Schema.org image object type. */
  public static final Resource ImageObject = ResourceFactory.createResource(SC + "ImageObject");
  /** Schema.org audio object type. */
  public static final Resource AudioObject = ResourceFactory.createResource(SC + "AudioObject");
  /** Croissant file-set class. */
  public static final Resource FileSet = ResourceFactory.createResource(CR + "FileSet");
  /** Schema.org URL data type. */
  public static final Resource URL = ResourceFactory.createResource(SC + "URL");
  /** Schema.org category-code class. */
  public static final Resource CategoryCode = ResourceFactory.createResource(SC + "CategoryCode");

  // Properties
  /** Schema.org item count property. */
  public static final Property itemCount = ResourceFactory.createProperty(SC + "itemCount");
  /** Schema.org identifier property. */
  public static final Property identifier = ResourceFactory.createProperty(SC + "identifier");
  /** Schema.org code value property. */
  public static final Property codeValue = ResourceFactory.createProperty(SC + "codeValue");
  /** Schema.org enumeration property. */
  public static final Property enumeration = ResourceFactory.createProperty(SC + "enumeration");
  /** Croissant property linking a source to its file object. */
  public static final Property fileObject = ResourceFactory.createProperty(CR + "fileObject");
  /** Schema.org sample-size property. */
  public static final Property sampleSize = ResourceFactory.createProperty(SC + "sampleSize");
  /** Schema.org description property. */
  public static final Property description = ResourceFactory.createProperty(SC + "description");
  /** Schema.org name property. */
  public static final Property name = ResourceFactory.createProperty(SC + "name");
  /** Croissant property linking a dataset to a record set. */
  public static final Property recordSet = ResourceFactory.createProperty(CR + "recordSet");
  /** Schema.org property linking a record set to a field. */
  public static final Property field = ResourceFactory.createProperty(SC + "field");
  /** Schema.org data-type property. */
  public static final Property dataType = ResourceFactory.createProperty(SC + "dataType");
  /** Schema.org extraction description property. */
  public static final Property extract = ResourceFactory.createProperty(SC + "extract");
  /** Schema.org column selector property. */
  public static final Property column = ResourceFactory.createProperty(SC + "column");
  /** Schema.org property linking a field to its source. */
  public static final Property source = ResourceFactory.createProperty(SC + "source");
  /** Schema.org conformance target property. */
  public static final Property conformsTo = ResourceFactory.createProperty(SC + "conformsTo");
  /** Schema.org version property. */
  public static final Property version = ResourceFactory.createProperty(SC + "version");
  /** Schema.org citation property. */
  public static final Property citation = ResourceFactory.createProperty(SC + "citation");
  /** Schema.org publication date property. */
  public static final Property datePublished = ResourceFactory.createProperty(SC + "datePublished");
  /** Croissant property describing included content. */
  public static final Property includes = ResourceFactory.createProperty(CR + "includes"); 
  /** Croissant property describing data biases. */
  public static final Property dataBiases = ResourceFactory.createProperty(CR + "dataBiases");
  /** Schema.org creator property. */
  public static final Property creator = ResourceFactory.createProperty(SC + "creator");
  /** Schema.org keywords property. */
  public static final Property keywords = ResourceFactory.createProperty(SC + "keywords");
  /** Schema.org license property. */
  public static final Property license = ResourceFactory.createProperty(SC + "license");
  /** Croissant property indicating personal or sensitive information. */
  public static final Property personalSensitiveInformation = ResourceFactory.createProperty(CR + "personalSensitiveInformation");
  /** Croissant data-collection description property. */
  public static final Property dataCollection = ResourceFactory.createProperty(CR + "dataCollection");
  /** Schema.org modification date property. */
  public static final Property dateModified = ResourceFactory.createProperty(SC + "dateModified");
  /** Schema.org creation date property. */
  public static final Property dateCreated = ResourceFactory.createProperty(SC + "dateCreated");
  /** Schema.org content-size property. */
  public static final Property contentSize = ResourceFactory.createProperty(SC + "contentSize");
  /** Schema.org software requirements property. */
  public static final Property softwareRequirements = ResourceFactory.createProperty(SC + "softwareRequirements");
  /** Schema.org software-application class. */
  public static final Resource SoftwareApplication = ResourceFactory.createResource(SC + "SoftwareApplication");
  /** Schema.org software version property. */
  public static final Property softwareVersion = ResourceFactory.createProperty(SC + "softwareVersion");
  /** Schema.org content URL property. */
  public static final Property contentUrl = ResourceFactory.createProperty(SC + "contentUrl");
  /** Schema.org encoding format property. */
  public static final Property encodingFormat = ResourceFactory.createProperty(SC + "encodingFormat");
  /** Schema.org distribution property. */
  public static final Property distribution = ResourceFactory.createProperty(SC + "distribution");


}
