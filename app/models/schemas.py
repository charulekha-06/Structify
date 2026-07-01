from datetime import date
from typing import List, Optional, Any, Dict, Generic, TypeVar, Literal
from pydantic import BaseModel, Field


# ----------------------------------------------------
# 1. Target Extraction Schemas (For Structured Outputs)
# ----------------------------------------------------

class InvoiceItem(BaseModel):
    description: str = Field(description="The description or name of the line item")
    quantity: Optional[float] = Field(None, description="The quantity of the item purchased")
    unit_price: Optional[float] = Field(None, description="The unit price of the item")
    total_amount: Optional[float] = Field(None, description="The total cost of this line item")


class InvoiceExtraction(BaseModel):
    vendor_name: str = Field(description="Name of the company or vendor issuing the invoice")
    invoice_number: Optional[str] = Field(None, description="The invoice identifier or number")
    invoice_date: Optional[date] = Field(None, description="The date the invoice was issued")
    due_date: Optional[date] = Field(None, description="The due date for payment")
    line_items: List[InvoiceItem] = Field(default=[], description="List of line items found on the invoice")
    subtotal: Optional[float] = Field(None, description="Subtotal amount before taxes or shipping fees")
    tax_amount: Optional[float] = Field(None, description="Total tax amount applied to the invoice")
    total_amount: float = Field(description="The final total amount due on the invoice")
    currency: str = Field(default="USD", description="The currency of the amounts (e.g., USD, EUR, INR)")


class ReceiptExtraction(BaseModel):
    merchant_name: str = Field(description="Name of the retail store or restaurant")
    merchant_address: Optional[str] = Field(None, description="Address or location of the merchant")
    transaction_date: Optional[date] = Field(None, description="The date the receipt was generated")
    items: List[str] = Field(default=[], description="List of item names or general descriptions purchased")
    total_amount: float = Field(description="The total amount paid on the receipt")
    payment_method: Optional[str] = Field(None, description="Payment method used (e.g., Cash, Credit Card, Apple Pay)")


# ----------------------------------------------------
# 1.1 Comprehensive Enterprise Extraction Schemas
# ----------------------------------------------------

class Address(BaseModel):
    street: Optional[str] = Field(None, description="Street address lines")
    city: Optional[str] = Field(None, description="City name")
    state: Optional[str] = Field(None, description="State, province, or region code/name")
    postal_code: Optional[str] = Field(None, description="Postal code or ZIP code")
    country: Optional[str] = Field(None, description="Country name or ISO code")
    raw_address: str = Field(description="Unstructured complete address string as it appears on the document")


class ContactInfo(BaseModel):
    name: str = Field(description="Full name of the individual or legal business entity name")
    email: Optional[str] = Field(None, description="Contact email address")
    phone: Optional[str] = Field(None, description="Contact telephone number")
    address: Optional[Address] = Field(None, description="Associated physical address details")


class HeaderInfo(BaseModel):
    document_type: str = Field(description="Document type description (e.g., Invoice, Receipt, PO, Bill)")
    document_id: Optional[str] = Field(None, description="Unique identifying number of the document (e.g. Invoice Number)")
    issue_date: Optional[date] = Field(None, description="Date the document was created or issued")
    due_date: Optional[date] = Field(None, description="Due date for payment if specified")
    tax_id: Optional[str] = Field(None, description="Tax identifier (e.g., VAT, GST, TIN) of the issuer")
    issuer: ContactInfo = Field(description="Details of the issuing party")
    recipient: ContactInfo = Field(description="Details of the receiving party")


class CustomField(BaseModel):
    name: str = Field(description="The key name, label, or header of the custom property")
    value: str = Field(description="The extracted value string associated with the property")


class LineItem(BaseModel):
    item_id: Optional[str] = Field(None, description="Product SKU, serial number, or item identifier code")
    description: str = Field(description="Description of the item or service provided")
    quantity: Optional[float] = Field(None, description="Quantity or number of units")
    unit_price: Optional[float] = Field(None, description="Price per individual unit")
    tax_amount: Optional[float] = Field(None, description="Tax amount specifically calculated for this line item")
    discount_amount: Optional[float] = Field(None, description="Discount amount specifically applied to this line item")
    total_amount: float = Field(description="Final net total charge for this line item")
    custom_fields: List[CustomField] = Field(default=[], description="Any item-level custom fields or additional properties")


class TotalsInfo(BaseModel):
    subtotal: Optional[float] = Field(None, description="Net sum of line items before tax, discounts, or shipping")
    tax_total: Optional[float] = Field(None, description="Total aggregated tax amount")
    discount_total: Optional[float] = Field(None, description="Total aggregated discount applied to the document")
    shipping_total: Optional[float] = Field(None, description="Total shipping or freight charge")
    grand_total: float = Field(description="Final total amount due on the document")
    currency: str = Field(default="USD", description="Currency code (e.g., USD, EUR, GBP)")


class ComprehensiveExtraction(BaseModel):
    header: HeaderInfo = Field(description="Top-level document metadata and contact parties")
    line_items: List[LineItem] = Field(default=[], description="List of individual line items purchased")
    totals: TotalsInfo = Field(description="Aggregated totals and currencies")
    custom_fields: List[CustomField] = Field(default=[], description="Any document-level custom fields or metadata")


# ----------------------------------------------------
# 2. API Response / Envelope Schemas
# ----------------------------------------------------

class ExtractionMetadata(BaseModel):
    page_count: int = Field(description="Number of pages in the processed document")
    character_count: int = Field(description="Number of raw text characters extracted from the document")
    processing_time_sec: float = Field(description="Total time taken to parse and extract data in seconds")


class ExtractionResponse(BaseModel):
    schema_type: str = Field(description="The type of schema targeted (e.g., 'invoice', 'receipt')")
    data: Dict[str, Any] = Field(description="The actual structured content conforming to the targeted extraction schema")
    metadata: ExtractionMetadata = Field(description="Metadata related to document ingestion and processing")


# ----------------------------------------------------
# 3. Document Representation Schema
# ----------------------------------------------------

class Document(BaseModel):
    filename: str = Field(description="The source filename of the PDF document")
    page_number: int = Field(description="The 1-based page number within the PDF document")
    text: str = Field(description="The extracted selectable text from the page")
    requires_ocr: bool = Field(description="True if the page contains no selectable text and requires OCR processing")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Metadata associated with the page or file")


# ----------------------------------------------------
# 4. Chunk Representation Schema
# ----------------------------------------------------

class Chunk(BaseModel):
    chunk_id: str = Field(description="Unique identifier for the text chunk")
    page_numbers: List[int] = Field(description="The list of page numbers (1-based) represented in this chunk")
    text: str = Field(description="The textual content of the chunk")
    estimated_tokens: int = Field(description="Estimated token count of the chunk text")


# ----------------------------------------------------
# 5. Generic Extraction Wrapper Schema
# ----------------------------------------------------

T = TypeVar("T", bound=BaseModel)

class LLMExtractedOutput(BaseModel, Generic[T]):
    extracted_fields: T = Field(description="The extracted fields matching the targeted configuration schema")
    confidence_score: float = Field(description="A confidence score between 0.0 and 1.0 representing extraction quality")
    missing_fields: List[str] = Field(default_factory=list, description="List of configured fields that could not be extracted from the chunk text")
    reasoning: Optional[str] = Field(None, description="Optional reasoning explanation behind the extraction decisions")


# ----------------------------------------------------
# 6. Validation Engine Report Schemas
# ----------------------------------------------------

class ValidationError(BaseModel):
    error_code: str = Field(description="System identifier code for this validation issue (e.g. MISSING_FIELD, MATH_MISMATCH)")
    severity: Literal["error", "warning"] = Field(description="Indicates error status (blocking) or warning (non-blocking notification)")
    message: str = Field(description="Human readable explanation of what failed validation")
    suggestion: str = Field(description="Actionable suggestion on how to fix or address the validation warning/error")
    field_path: Optional[str] = Field(None, description="Json-path notation referencing the invalid data field (e.g., 'header.issuer.name')")


class ValidationReport(BaseModel):
    is_valid: bool = Field(description="True if there are zero errors of severity 'error'")
    errors: List[ValidationError] = Field(default=[], description="List of blocking validation errors")
    warnings: List[ValidationError] = Field(default=[], description="List of non-blocking validation warnings")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Metadata related to validation execution parameters")


# ----------------------------------------------------
# 7. Tabular/Row Validation Report Schema
# ----------------------------------------------------

class RowValidationReport(BaseModel):
    expected_rows: int = Field(description="The expected count of line items/rows")
    total_rows_found: int = Field(description="The actual number of rows extracted from the document")
    rows_missing: int = Field(description="The number of rows missing (expected - found)")
    duplicate_rows: int = Field(description="The number of identical duplicate rows detected")
    blank_rows: int = Field(description="The number of empty or blank rows extracted")
    rows_with_errors: int = Field(description="The number of rows that failed datatype/content rules")
    validation_percentage: float = Field(description="Overall validation score between 0.0 and 100.0 representing row extraction quality")
    status: Literal["SUCCESS", "FAILED"] = Field(description="Status of row-level verification ('SUCCESS' or 'FAILED')")
    details: List[str] = Field(default=[], description="Detailed descriptive logs outlining row validation anomalies")


# ----------------------------------------------------
# 8. Feedback Report Schemas
# ----------------------------------------------------

class FeedbackInput(BaseModel):
    processing_time_sec: float = Field(description="Processing time in seconds")
    pages_processed: int = Field(description="Number of pages processed")
    rows_processed: int = Field(description="Number of tabular rows processed")
    validation_summary: Dict[str, Any] = Field(description="Validation results summary (e.g. status, error counts)")
    extraction_accuracy: float = Field(description="Extraction validation accuracy percentage (0.0 to 100.0)")
    warnings: List[str] = Field(default=[], description="List of non-blocking warning strings or labels")
    errors: List[str] = Field(default=[], description="List of blocking error strings or labels")
    suggestions: List[str] = Field(default=[], description="Actionable recommendations derived from the metrics")


# ----------------------------------------------------
# 9. Batch Processor Report Schemas
# ----------------------------------------------------

class BatchSummaryReport(BaseModel):
    total_pdfs: int = Field(description="Total count of PDFs present in the batch directory")
    successful_pdfs: int = Field(description="Number of PDFs processed successfully")
    failed_pdfs: int = Field(description="Number of PDFs that failed extraction")
    average_processing_time_sec: float = Field(description="Average runtime per PDF in seconds")
    average_confidence: float = Field(description="Average extraction confidence score (0.0 to 1.0) across successes")
    validation_statistics: Dict[str, int] = Field(description="Count of validation statuses (e.g. 'SUCCESS' vs 'FAILED')")
    timestamp: str = Field(description="ISO timestamp representing the batch run completion time")






