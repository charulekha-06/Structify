import fitz
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.main import app
from app.api.dependencies import get_openai_service
from app.services.pdf_service import PDFService
from app.services.data_service import DataService
from app.models.schemas import InvoiceExtraction, InvoiceItem

client = TestClient(app)


def generate_mock_pdf_bytes(text: str) -> bytes:
    """Generates a simple 1-page PDF document containing the specified text in-memory."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)  # insert text at 72, 72 pt (1 inch margins)
    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes


def test_pdf_parsing():
    """Verifies that the PDF Service correctly parses text from bytes."""
    invoice_text = "Acme Corp Invoice\nNumber: INV-1023\nTotal: $150.00"
    pdf_bytes = generate_mock_pdf_bytes(invoice_text)
    
    parsed_text, metadata = PDFService.extract_text_from_bytes(pdf_bytes)
    
    assert "Acme Corp Invoice" in parsed_text
    assert "INV-1023" in parsed_text
    assert "Total: $150.00" in parsed_text
    assert metadata["page_count"] == 1
    assert metadata["character_count"] > 0


def test_pandas_financial_validation():
    """Verifies that DataService checks subtotal, tax and total math using Pandas."""
    items = [
        InvoiceItem(description="Item A", quantity=2, unit_price=25.0, total_amount=50.0),
        InvoiceItem(description="Item B", quantity=1, unit_price=50.0, total_amount=50.0)
    ]
    
    # Test case 1: Matching financials (Subtotal: 100, Tax: 10, Total: 110)
    result = DataService.analyze_invoice_financials(
        line_items=items,
        subtotal=100.0,
        tax_amount=10.0,
        total_amount=110.0
    )
    assert result["calculated_subtotal"] == 100.0
    assert result["calculated_total"] == 110.0
    assert result["discrepancy_detected"] is False
    
    # Test case 2: Discrepant total (Calculated sum total is 110, but stated total is 150)
    result_discrepant = DataService.analyze_invoice_financials(
        line_items=items,
        subtotal=100.0,
        tax_amount=10.0,
        total_amount=150.0
    )
    assert result_discrepant["discrepancy_detected"] is True
    assert result_discrepant["discrepancy_amount"] == 40.0


def test_api_extraction_endpoint():
    """Tests the FastAPI extraction endpoint with a mock OpenAI response."""
    # 1. Create a mock OpenAI Service
    mock_openai_service = MagicMock()
    
    # Create the structured extraction output we want our mock to return
    mock_invoice = InvoiceExtraction(
        vendor_name="Acme Corporation",
        invoice_number="INV-2026",
        line_items=[
            InvoiceItem(description="Consulting", quantity=5, unit_price=100.0, total_amount=500.0)
        ],
        subtotal=500.0,
        tax_amount=0.0,
        total_amount=500.0,
        currency="USD"
    )
    mock_openai_service.extract_structured_data.return_value = mock_invoice

    # Override the FastAPI dependency
    app.dependency_overrides[get_openai_service] = lambda: mock_openai_service

    # 2. Prepare mock PDF upload
    pdf_bytes = generate_mock_pdf_bytes("Acme Corporation\nINV-2026\nConsulting 5x $100 = $500")
    
    # 3. Call endpoint
    response = client.post(
        "/api/v1/extract",
        files={"file": ("invoice.pdf", pdf_bytes, "application/pdf")},
        data={"schema_type": "invoice"}
    )
    
    # Clear overrides
    app.dependency_overrides.clear()
    
    # 4. Verify API response
    assert response.status_code == 200
    json_data = response.json()
    
    assert json_data["schema_type"] == "invoice"
    assert json_data["data"]["vendor_name"] == "Acme Corporation"
    assert json_data["data"]["invoice_number"] == "INV-2026"
    assert json_data["data"]["total_amount"] == 500.0
    assert json_data["data"]["_financial_validation"]["discrepancy_detected"] is False
    assert json_data["metadata"]["page_count"] == 1
    assert json_data["metadata"]["character_count"] > 0
    assert "processing_time_sec" in json_data["metadata"]


def test_pdf_reader_module(tmp_path):
    """Verifies that PDFService scans a directory, detects selectable text vs OCR requirements, and returns Document objects."""
    import os
    
    # 1. Create a temporary folder structure
    input_dir = tmp_path / "input_pdfs"
    input_dir.mkdir()
    
    # 2. Write a PDF with selectable text
    selectable_path = input_dir / "selectable.pdf"
    doc_sel = fitz.open()
    page_sel = doc_sel.new_page(width=595, height=842) # standard A4
    page_sel.insert_text((72, 72), "This is selectable text content in a document.")
    doc_sel.save(str(selectable_path))
    doc_sel.close()
    
    # 3. Write a PDF without selectable text (scanned image page replica)
    scanned_path = input_dir / "scanned.pdf"
    doc_scan = fitz.open()
    doc_scan.new_page(width=595, height=842) # blank page
    doc_scan.save(str(scanned_path))
    doc_scan.close()
    
    # Define a blank mock OCR provider to bypass local Tesseract binary requirements
    class BlankOCRProvider:
        def perform_ocr(self, image_bytes: bytes) -> str:
            return ""
            
    # 4. Run the process_input_directory service method with the mock provider
    documents = PDFService.process_input_directory(str(input_dir), ocr_provider=BlankOCRProvider())
    
    # 5. Assertions
    assert len(documents) == 2
    
    # Ensure sorting/filenames match
    doc_map = {doc.filename: doc for doc in documents}
    assert "selectable.pdf" in doc_map
    assert "scanned.pdf" in doc_map
    
    # Check selectable PDF document details
    sel_doc = doc_map["selectable.pdf"]
    assert sel_doc.page_number == 1
    assert "selectable text content" in sel_doc.text
    assert sel_doc.requires_ocr is False
    assert sel_doc.metadata["width"] == 595
    assert sel_doc.metadata["height"] == 842
    
    # Check scanned/blank PDF document details
    scan_doc = doc_map["scanned.pdf"]
    assert scan_doc.page_number == 1
    assert scan_doc.text.strip() == ""
    assert scan_doc.requires_ocr is True
    assert scan_doc.metadata["width"] == 595
    assert scan_doc.metadata["height"] == 842


def test_ocr_factory_and_providers():
    """Verifies that the OCR Factory instantiates providers and conforms to the abstraction interface."""
    from app.services.ocr_service import OCRFactory, TesseractOCR, AzureOCR, GoogleOCR
    
    # Test correct instantiations
    assert isinstance(OCRFactory.get_provider("tesseract"), TesseractOCR)
    assert isinstance(OCRFactory.get_provider("azure"), AzureOCR)
    assert isinstance(OCRFactory.get_provider("google"), GoogleOCR)
    
    # Test case insensitivity and whitespace trimming
    assert isinstance(OCRFactory.get_provider("  Tesseract  "), TesseractOCR)
    
    # Test invalid provider name
    with pytest.raises(ValueError):
        OCRFactory.get_provider("unsupported_ocr_engine")

    # Test NotImplemented stubs
    azure = OCRFactory.get_provider("azure")
    with pytest.raises(NotImplementedError):
        azure.perform_ocr(b"dummy_bytes")
        
    google = OCRFactory.get_provider("google")
    with pytest.raises(NotImplementedError):
        google.perform_ocr(b"dummy_bytes")


def test_pdf_extraction_with_mock_ocr(tmp_path):
    """Verifies that PDFService calls the swappable OCR provider when page text is missing."""
    from app.services.ocr_service import OCRProvider
    
    # 1. Create a mock OCR provider conforming to interface
    class MockOCRProvider(OCRProvider):
        def perform_ocr(self, image_bytes: bytes) -> str:
            return "OCR Extracted Text!"
            
    # 2. Write a blank PDF
    blank_pdf = tmp_path / "blank_scanned.pdf"
    doc = fitz.open()
    doc.new_page(width=500, height=500)
    doc.save(str(blank_pdf))
    doc.close()
    
    # 3. Extract text passing mock OCR provider
    docs = PDFService.extract_text_from_file(str(blank_pdf), ocr_provider=MockOCRProvider())
    
    # 4. Assertions
    assert len(docs) == 1
    page_doc = docs[0]
    assert page_doc.requires_ocr is False  # successfully OCR'd
    assert page_doc.text == "OCR Extracted Text!"
    assert page_doc.metadata["ocr_applied"] is True
    assert page_doc.metadata["ocr_provider"] == "MockOCRProvider"


def test_tesseract_ocr_missing_binary():
    """Verifies that TesseractOCR logs and handles missing system binary gracefully."""
    import io
    from PIL import Image
    from app.services.ocr_service import TesseractOCR
    from app.core.exceptions import OCREngineException
    from app.config import settings
    
    # Generate a valid, empty PIL image byte stream to bypass PIL's Image.open validation
    img = Image.new("RGB", (10, 10), color="white")
    img_bytes_io = io.BytesIO()
    img.save(img_bytes_io, format="PNG")
    valid_image_bytes = img_bytes_io.getvalue()
    
    # Point TESSERACT_CMD to an invalid path to simulate a missing binary
    original_cmd = settings.TESSERACT_CMD
    settings.TESSERACT_CMD = "/usr/bin/non_existent_tesseract_executable_path"
    
    tess = TesseractOCR()
    with pytest.raises(OCREngineException) as exc_info:
        tess.perform_ocr(valid_image_bytes)
        
    assert "Tesseract binary is not installed" in str(exc_info.value)
    
    # Reset configuration
    settings.TESSERACT_CMD = original_cmd


def test_chunk_token_estimation_and_table_format():
    """Verifies that ChunkingService estimates tokens and formats Markdown tables correctly."""
    from app.services.chunking_service import ChunkingService
    
    svc = ChunkingService()
    
    # 1. Test token estimation
    assert svc.estimate_tokens("Hello world") > 0
    assert svc.estimate_tokens("") == 0
    
    # 2. Test Markdown table formatting
    table_data = [
        ["Name", "Age"],
        ["Alice", "30"],
        ["Bob", "25"]
    ]
    md_table = svc._format_as_markdown_table(table_data)
    
    assert "| Name  | Age |" in md_table
    assert "|-------|-----|" in md_table
    assert "| Alice | 30  |" in md_table
    assert "| Bob   | 25  |" in md_table


def test_chunk_splitting_logic_with_table_preservation(monkeypatch):
    """Verifies that ChunkingService groups segments, preserves table integrity, and keeps overlapping context."""
    from app.services.chunking_service import ChunkingService, DocumentSegment
    
    svc = ChunkingService()
    
    # Pre-defined segments to test chunk grouping
    mock_segments = [
        DocumentSegment(text="Paragraph 1 content.", page_number=1, is_table=False, token_count=80),
        DocumentSegment(text="Paragraph 2 content.", page_number=1, is_table=False, token_count=70),
        DocumentSegment(text="| Table Header |\n|---|", page_number=2, is_table=True, token_count=100),
        DocumentSegment(text="Paragraph 3 content.", page_number=3, is_table=False, token_count=90),
    ]
    
    # Mock extract_segments method to return our predefined segments
    monkeypatch.setattr(svc, "extract_segments", lambda path: mock_segments)
    
    # Split with a size limit of 160 tokens, overlap limit of 80 tokens
    chunks = svc.split_into_chunks("dummy_path.pdf", chunk_size=160, chunk_overlap=80)
    
    # Verify split results:
    # Segment 1 (80) + Segment 2 (70) = 150 tokens. Fits in Chunk 1.
    # Segment 3 (100) is a table. Added to Chunk 2. Lookback overlap includes Segment 2 (70 tokens <= 80 overlap threshold).
    # Chunk 2 contains Segment 2 + Segment 3 = 170 tokens.
    # Segment 4 (90) is added to Chunk 3. Lookback overlap includes Segment 3 (100 tokens > 80 overlap threshold, so skipped).
    # Chunk 3 contains Segment 4 = 90 tokens.
    
    assert len(chunks) == 3
    
    # Chunk 1
    assert chunks[0].page_numbers == [1]
    assert "Paragraph 1 content" in chunks[0].text
    assert "Paragraph 2 content" in chunks[0].text
    assert chunks[0].estimated_tokens == 150
    
    # Chunk 2 (preserves table Segment 3, overlap includes Segment 2)
    assert chunks[1].page_numbers == [1, 2]
    assert "Paragraph 2 content" in chunks[1].text
    assert "Table Header" in chunks[1].text
    assert chunks[1].estimated_tokens == 170
    
    # Chunk 3
    assert chunks[2].page_numbers == [3]
    assert "Paragraph 3 content" in chunks[2].text
    assert chunks[2].estimated_tokens == 90


def test_llm_extraction_service_success():
    """Verifies that LLMExtractionService extracts wrapped structured data successfully."""
    from app.services.llm_extraction_service import LLMExtractionService
    from app.models.schemas import LLMExtractedOutput, ReceiptExtraction
    
    svc = LLMExtractionService()
    
    # 1. Setup mock completions return value
    mock_receipt = ReceiptExtraction(
        merchant_name="Target",
        merchant_address="123 Main St",
        transaction_date="2026-06-01",
        items=["Shampoo", "Soap"],
        total_amount=25.50,
        payment_method="Credit Card"
    )
    mock_extracted_output = LLMExtractedOutput[ReceiptExtraction](
        extracted_fields=mock_receipt,
        confidence_score=0.95,
        missing_fields=[],
        reasoning="Extracted merchant and items cleanly."
    )
    
    mock_response = MagicMock()
    mock_response.choices[0].message.parsed = mock_extracted_output
    mock_response.choices[0].message.refusal = None
    
    svc.client = MagicMock()
    svc.client.beta.chat.completions.parse.return_value = mock_response
    
    # 2. Execute extraction
    result = svc.extract_from_chunk("test receipt text", ReceiptExtraction)
    
    # 3. Assertions
    assert result.confidence_score == 0.95
    assert result.extracted_fields.merchant_name == "Target"
    assert result.extracted_fields.total_amount == 25.50
    assert result.missing_fields == []
    assert "merchant and items" in result.reasoning
    
    # Verify OpenAI call arguments
    svc.client.beta.chat.completions.parse.assert_called_once()


def test_llm_extraction_service_retry_and_backoff():
    """Verifies that LLMExtractionService retries on exception/refusal and succeeds on subsequent try."""
    from app.services.llm_extraction_service import LLMExtractionService
    from app.models.schemas import LLMExtractedOutput, ReceiptExtraction
    
    svc = LLMExtractionService()
    
    # Setup mock behaviors for 3 attempts:
    # 1. Attempt 1: Raises APIError
    # 2. Attempt 2: Returns None with refusal
    # 3. Attempt 3: Returns valid parsed object
    mock_receipt = ReceiptExtraction(merchant_name="Costco", total_amount=100.0)
    mock_success_output = LLMExtractedOutput[ReceiptExtraction](
        extracted_fields=mock_receipt,
        confidence_score=0.9,
        missing_fields=[],
        reasoning="Extracted costco details."
    )
    
    mock_resp_refusal = MagicMock()
    mock_resp_refusal.choices[0].message.parsed = None
    mock_resp_refusal.choices[0].message.refusal = "Politeness check failed"
    
    mock_resp_success = MagicMock()
    mock_resp_success.choices[0].message.parsed = mock_success_output
    mock_resp_success.choices[0].message.refusal = None
    
    svc.client = MagicMock()
    svc.client.beta.chat.completions.parse.side_effect = [
        RuntimeError("Connection Timeout"),
        mock_resp_refusal,
        mock_resp_success
    ]
    
    # Execute extraction with small initial_delay to speed up tests
    result = svc.extract_from_chunk(
        text="test costco chunk", 
        schema=ReceiptExtraction, 
        max_retries=3, 
        initial_delay=0.01
    )
    
    assert result.confidence_score == 0.9
    assert result.extracted_fields.merchant_name == "Costco"
    assert svc.client.beta.chat.completions.parse.call_count == 3


def test_llm_extraction_service_failure_exhausted():
    """Verifies that LLMExtractionService raises AIExtractionException when all retries are exhausted."""
    from app.services.llm_extraction_service import LLMExtractionService
    from app.models.schemas import ReceiptExtraction
    from app.core.exceptions import AIExtractionException
    
    svc = LLMExtractionService()
    svc.client = MagicMock()
    # Throw exceptions continuously
    svc.client.beta.chat.completions.parse.side_effect = RuntimeError("Permanent Failure")
    
    with pytest.raises(AIExtractionException) as exc_info:
        svc.extract_from_chunk(
            text="test text",
            schema=ReceiptExtraction,
            max_retries=2,
            initial_delay=0.01
        )
        
    assert "Failed structured extraction after 2 attempts" in str(exc_info.value)
    assert svc.client.beta.chat.completions.parse.call_count == 2


def test_comprehensive_extraction_validation_success():
    """Verifies that a fully formatted valid dictionary parses cleanly into ComprehensiveExtraction."""
    from app.models.schemas import ComprehensiveExtraction
    
    valid_payload = {
        "header": {
            "document_type": "Invoice",
            "document_id": "INV-2026-99",
            "issue_date": "2026-06-15",
            "due_date": "2026-07-15",
            "tax_id": "US-123456789",
            "issuer": {
                "name": "Acme Solutions Corp",
                "email": "billing@acme.com",
                "phone": "+1-555-0199",
                "address": {
                    "street": "100 Innovation Way",
                    "city": "Techopolis",
                    "state": "CA",
                    "postal_code": "94016",
                    "country": "USA",
                    "raw_address": "100 Innovation Way, Techopolis, CA 94016, USA"
                }
            },
            "recipient": {
                "name": "Scripbox Inc",
                "email": "ap@scripbox.com",
                "address": {
                    "raw_address": "456 Enterprise Boulevard, Bangalore, India"
                }
            }
        },
        "line_items": [
            {
                "item_id": "SKU-990",
                "description": "API Maintenance Support",
                "quantity": 10.0,
                "unit_price": 120.0,
                "tax_amount": 120.0,
                "discount_amount": 0.0,
                "total_amount": 1200.0,
                "custom_fields": [
                    {"name": "department_code", "value": "ENG-44"}
                ]
            }
        ],
        "totals": {
            "subtotal": 1200.0,
            "tax_total": 120.0,
            "discount_total": 0.0,
            "shipping_total": 0.0,
            "grand_total": 1320.0,
            "currency": "USD"
        },
        "custom_fields": [
            {"name": "payment_terms", "value": "Net 30"}
        ]
    }
    
    # Validation should succeed
    extraction = ComprehensiveExtraction.model_validate(valid_payload)
    
    assert extraction.header.document_type == "Invoice"
    assert extraction.header.issuer.name == "Acme Solutions Corp"
    assert extraction.header.recipient.address.raw_address == "456 Enterprise Boulevard, Bangalore, India"
    assert len(extraction.line_items) == 1
    assert extraction.line_items[0].item_id == "SKU-990"
    assert extraction.line_items[0].custom_fields[0].name == "department_code"
    assert extraction.totals.grand_total == 1320.0
    assert extraction.custom_fields[0].value == "Net 30"


def test_comprehensive_extraction_validation_failures():
    """Verifies that Pydantic automatically catches incorrect data types and returns validation errors."""
    from pydantic import ValidationError
    from app.models.schemas import ComprehensiveExtraction
    
    # 1. Invalid payload: grand_total is a non-numeric string, and issue_date is an invalid date format
    invalid_payload = {
        "header": {
            "document_type": "Bill",
            "issue_date": "invalid-date-string-format",
            "issuer": {"name": "Vendor A"},
            "recipient": {"name": "Recipient B"}
        },
        "totals": {
            "grand_total": "not-a-valid-float-number",
            "currency": "EUR"
        }
    }
    
    with pytest.raises(ValidationError) as exc_info:
        ComprehensiveExtraction.model_validate(invalid_payload)
        
    errors = exc_info.value.errors()
    
    # We expect multiple validation errors (invalid date, and non-float grand_total)
    assert len(errors) >= 2
    
    # Gather error details to check path and type matching
    error_fields = {tuple(err["loc"]) for err in errors}
    
    assert ("header", "issue_date") in error_fields
    assert ("totals", "grand_total") in error_fields


def test_validation_engine_rules():
    """Verifies that the ValidationEngine registers, executes, and outputs complete reports for all rule types."""
    from app.services.validation_engine import (
        ValidationEngine,
        RequiredFieldsRule,
        RegexValidationRule,
        DateRangeRule,
        NumericRangeRule,
        DuplicateDetectionRule,
        TotalsVerificationRule,
        CustomCallableRule
    )
    from app.models.schemas import ValidationError
    
    # 1. Setup mock invoice payload to validate
    payload = {
        "header": {
            "document_type": "Invoice",
            "document_id": "INV-2026-X",  # Mismatches regex r"^INV-\d{4}-\d+$"
            "issue_date": "2026-06-15",
            "due_date": "2026-06-10",     # Prior to issue date
            "issuer": {"name": ""},       # Empty mandatory name
            "recipient": {"name": "Recipient Org", "email": "test@gmail.com"}
        },
        "line_items": [
            {"description": "Support", "total_amount": 100.0, "quantity": -5.0}, # Negative quantity
            {"description": "Support", "total_amount": 100.0, "quantity": 1.0}   # Duplicate item signature
        ],
        "totals": {
            "subtotal": 100.0,
            "tax_total": 10.0,
            "discount_total": 0.0,
            "grand_total": 150.0          # Mismatches subtotal + tax = 110
        }
    }
    
    # 2. Register rules in ValidationEngine
    engine = ValidationEngine()
    engine.register_rule(RequiredFieldsRule(["header.issuer.name", "header.document_id"]))
    engine.register_rule(RegexValidationRule("header.document_id", r"^INV-\d{4}-\d+$", "Invalid format"))
    engine.register_rule(DateRangeRule("header.issue_date", "header.due_date"))
    engine.register_rule(NumericRangeRule("line_items.0.quantity", min_val=0.0))
    engine.register_rule(DuplicateDetectionRule("line_items", ["description", "total_amount"]))
    engine.register_rule(TotalsVerificationRule("totals.subtotal", "totals.tax_total", "totals.discount_total", "totals.grand_total"))
    
    # Add a custom rule that checks recipient email domain
    def custom_email_validator(data):
        email = data.get("header", {}).get("recipient", {}).get("email", "")
        if email and not email.endswith("@scripbox.com"):
            return [
                ValidationError(
                    error_code="INVALID_RECIPIENT_DOMAIN",
                    severity="warning",
                    message="Recipient email is not an internal scripbox.com address.",
                    suggestion="Ensure recipient organization matches corporate profiles.",
                    field_path="header.recipient.email"
                )
            ]
        return []
        
    engine.register_rule(CustomCallableRule(custom_email_validator))
    
    # 3. Execute validation
    report = engine.validate(payload)
    
    # 4. Assertions
    assert report.is_valid is False  # contains blocking errors
    
    # Inspect errors and warnings count
    assert len(report.errors) > 0
    assert len(report.warnings) > 0
    
    # Map error codes
    error_codes = {err.error_code for err in report.errors}
    warning_codes = {warn.error_code for warn in report.warnings}
    
    assert "MISSING_FIELD" in error_codes        # Empty issuer name
    assert "REGEX_MISMATCH" in error_codes       # document_id format
    assert "INVALID_DATE_RANGE" in error_codes   # due_date prior to issue
    assert "NUMERIC_OUT_OF_RANGE" in error_codes # Negative quantity
    assert "TOTALS_MISMATCH" in error_codes      # 110 != 150
    
    assert "DUPLICATE_ENTRY" in warning_codes           # Line item duplication
    assert "INVALID_RECIPIENT_DOMAIN" in warning_codes  # Gmail recipient
    
    # Verify metadata details
    assert report.metadata["rules_executed"] == 7
    assert report.metadata["total_issues_found"] == len(report.errors) + len(report.warnings)


def test_row_validator_service():
    """Verifies that RowValidatorService audits line count discrepancies, duplicate lines, blank rows, and validation percentages."""
    from app.services.row_validator import RowValidatorService
    
    # Test case 1: Perfect match
    clean_rows = [
        {"item": "A", "price": 10.0},
        {"item": "B", "price": 20.0},
        {"item": "C", "price": 30.0}
    ]
    report_clean = RowValidatorService.validate_rows(
        extracted_rows=clean_rows,
        expected_row_count=3,
        row_error_check=lambda r: float(r.get("price") or 0.0) <= 0.0
    )
    
    assert report_clean.status == "SUCCESS"
    assert report_clean.validation_percentage == 100.0
    assert report_clean.total_rows_found == 3
    assert report_clean.rows_missing == 0
    assert report_clean.duplicate_rows == 0
    assert report_clean.blank_rows == 0
    assert report_clean.rows_with_errors == 0
    
    # Test case 2: Discrepancy match (matching user requirements)
    # Expected: 3000, Found: 2994 (Missing: 6), Duplicates: 2, Blank: 1, Errors: 1 (price <= 0)
    dirty_rows = []
    # Create 2990 unique valid rows
    for i in range(2990):
        dirty_rows.append({"item": f"Item {i}", "price": 10.0})
    # Add 2 duplicate rows
    dirty_rows.append({"item": "Item 0", "price": 10.0})
    dirty_rows.append({"item": "Item 1", "price": 10.0})
    # Add 1 blank row
    dirty_rows.append({"item": "  ", "price": None})
    # Add 1 row with error (non-positive price)
    dirty_rows.append({"item": "Error Item", "price": -5.0})
    
    def price_error_checker(r):
        price_val = r.get("price")
        return price_val is not None and float(price_val) <= 0.0
        
    report_dirty = RowValidatorService.validate_rows(
        extracted_rows=dirty_rows,
        expected_row_count=3000,
        row_error_check=price_error_checker
    )
    
    assert report_dirty.status == "FAILED"
    assert report_dirty.expected_rows == 3000
    assert report_dirty.total_rows_found == 2994
    assert report_dirty.rows_missing == 6
    assert report_dirty.duplicate_rows == 2
    assert report_dirty.blank_rows == 1
    assert report_dirty.rows_with_errors == 1
    # Validation score calculation: (2994 - 2 - 1 - 1) / 3000 * 100 = 2990 / 3000 * 100 = 99.67%
    assert report_dirty.validation_percentage == 99.67
    assert len(report_dirty.details) > 0


def test_feedback_generator_service():
    """Verifies that FeedbackGeneratorService correctly outputs JSON, CSV, multi-sheet Excel, and Markdown reports."""
    import io
    import json
    import pandas as pd
    from app.models.schemas import FeedbackInput
    from app.services.feedback_generator import FeedbackGeneratorService
    
    # 1. Instantiate FeedbackInput data
    input_data = FeedbackInput(
        processing_time_sec=2.5,
        pages_processed=3,
        rows_processed=10,
        validation_summary={"status": "FAILED", "issue_count": 2},
        extraction_accuracy=90.0,
        errors=["Required field header.document_id is missing."],
        warnings=["Duplicate line item found."],
        suggestions=["Verify page range scan on page 1."]
    )
    
    # 2. Check JSON report
    json_report = FeedbackGeneratorService.generate_json_report(input_data)
    parsed_json = json.loads(json_report)
    assert parsed_json["processing_time_sec"] == 2.5
    assert parsed_json["extraction_accuracy"] == 90.0
    assert "timestamp" in parsed_json
    
    # 3. Check CSV report
    csv_report = FeedbackGeneratorService.generate_csv_report(input_data)
    assert "FEEDBACK REPORT AUDIT" in csv_report
    assert "Processing Time (sec),2.5" in csv_report
    assert "Error,Required field header.document_id is missing." in csv_report
    
    # 4. Check Markdown report
    md_report = FeedbackGeneratorService.generate_markdown_report(input_data)
    assert "# Document Extraction Quality Audit Report" in md_report
    assert "🟢 SUCCESS" not in md_report
    assert "🔴 FAILED" in md_report
    assert "Processing Time" in md_report
    assert "90.0%" in md_report
    
    # 5. Check Excel report
    excel_bytes = FeedbackGeneratorService.generate_excel_report(input_data)
    assert isinstance(excel_bytes, bytes)
    
    # Load back using Pandas to confirm sheets
    sheets = pd.read_excel(io.BytesIO(excel_bytes), sheet_name=None)
    assert "Summary" in sheets
    assert "Issues & Suggestions" in sheets
    
    summary_df = sheets["Summary"]
    assert "Metric" in summary_df.columns
    assert "Value" in summary_df.columns
    
    status_row = summary_df[summary_df["Metric"] == "Validation Status"]
    assert status_row.iloc[0]["Value"] == "FAILED"
    
    issues_df = sheets["Issues & Suggestions"]
    assert len(issues_df) == 3  # 1 Error + 1 Warning + 1 Suggestion


@pytest.mark.anyio
async def test_batch_processor_service(tmp_path):
    """Verifies BatchProcessorService concurrently processes PDF folders, saves JSON files, and builds master reports."""
    import os
    import fitz
    from app.services.batch_processor import BatchProcessorService
    from app.models.schemas import ReceiptExtraction, LLMExtractedOutput
    
    # 1. Setup mock input and output directories
    input_dir = tmp_path / "batch_input"
    input_dir.mkdir()
    output_dir = tmp_path / "batch_output"
    output_dir.mkdir()
    
    # 2. Write 3 valid blank single-page PDFs using PyMuPDF (fitz)
    for i in range(3):
        pdf_path = input_dir / f"test_doc_{i}.pdf"
        doc = fitz.open()
        doc.new_page(width=500, height=500)
        doc.save(str(pdf_path))
        doc.close()
        
    # 3. Instantiate service and mock OpenAI parse completions
    batch_processor = BatchProcessorService()
    batch_processor.llm_service.client = MagicMock()
    
    mock_parsed_envelope = LLMExtractedOutput[ReceiptExtraction](
        extracted_fields=ReceiptExtraction(
            merchant_name="Target Store",
            total_amount=50.0,
            items=["item 1", "item 2"]
        ),
        confidence_score=0.98,
        missing_fields=[],
        reasoning="Successfully completed structured extraction test case."
    )
    
    mock_completion = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.parsed = mock_parsed_envelope
    mock_completion.choices = [mock_choice]
    
    batch_processor.llm_service.client.beta.chat.completions.parse.return_value = mock_completion
    
    # 4. Execute Batch Processing
    report = await batch_processor.process_batch(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        schema=ReceiptExtraction,
        max_concurrency=2,
        max_retries=1
    )
    
    # 5. Assertions
    assert report.total_pdfs == 3
    assert report.successful_pdfs == 3
    assert report.failed_pdfs == 0
    assert report.average_confidence == 0.98
    assert report.validation_statistics == {"SUCCESS": 3, "FAILED": 0}
    assert "timestamp" in report.model_dump()
    
    # Check that individual JSON extraction files were successfully saved
    for i in range(3):
        saved_file = output_dir / f"test_doc_{i}_extracted.json"
        assert saved_file.exists()


def test_batch_endpoints():
    """Verifies end-to-end FastAPI batch processing router endpoints using mock file uploads and background tasks."""
    from unittest.mock import patch
    import io
    import pandas as pd
    from app.models.schemas import LLMExtractedOutput, InvoiceExtraction
    
    # 1. Create in-memory PDF files
    pdf_bytes1 = generate_mock_pdf_bytes("Invoice 1 Data")
    pdf_bytes2 = generate_mock_pdf_bytes("Invoice 2 Data")
    
    # 2. Call POST /upload
    files = [
        ("files", ("invoice1.pdf", pdf_bytes1, "application/pdf")),
        ("files", ("invoice2.pdf", pdf_bytes2, "application/pdf"))
    ]
    
    upload_response = client.post("/api/v1/upload", files=files)
    assert upload_response.status_code == 201
    
    upload_json = upload_response.json()
    assert "job_id" in upload_json
    assert upload_json["status"] == "PENDING"
    assert upload_json["files_uploaded"] == 2
    
    job_id = upload_json["job_id"]
    
    # 3. Call POST /process with mocked LLMExtractionService
    mock_extracted_invoice = LLMExtractedOutput[InvoiceExtraction](
        extracted_fields=InvoiceExtraction(
            invoice_id="INV-2026-99",
            vendor_name="Acme Corp",
            line_items=[],
            subtotal=100.0,
            tax_amount=10.0,
            total_amount=110.0
        ),
        confidence_score=0.96,
        missing_fields=[],
        reasoning="Successfully completed mock structured extraction endpoint test case."
    )
    
    # Patch the LLMExtractionService to avoid real OpenAI API requests
    with patch("app.services.batch_processor.LLMExtractionService.extract_from_chunk", return_value=mock_extracted_invoice):
        process_response = client.post("/api/v1/process", data={"job_id": job_id, "schema_type": "invoice"})
        
    assert process_response.status_code == 202
    process_json = process_response.json()
    assert process_json["job_id"] == job_id
    assert process_json["status"] == "PROCESSING"
    
    # 4. Call GET /status/{job_id}
    # (FastAPI TestClient executes background tasks synchronously at request completion)
    status_response = client.get(f"/api/v1/status/{job_id}")
    assert status_response.status_code == 200
    
    status_json = status_response.json()
    assert status_json["job_id"] == job_id
    assert status_json["status"] == "COMPLETED"
    assert status_json["total_files"] == 2
    assert status_json["processed_files"] == 2
    assert status_json["report"]["successful_pdfs"] == 2
    assert status_json["report"]["average_confidence"] == 0.96
    
    # 5. Call GET /download/{job_id} for multiple formats
    # JSON format
    dl_json = client.get(f"/api/v1/download/{job_id}?format=json")
    assert dl_json.status_code == 200
    assert dl_json.headers["content-type"] == "application/json"
    assert "report_" in dl_json.headers["content-disposition"]
    assert dl_json.json()["extraction_accuracy"] == 96.0
    
    # CSV format
    dl_csv = client.get(f"/api/v1/download/{job_id}?format=csv")
    assert dl_csv.status_code == 200
    assert dl_csv.headers["content-type"] == "text/csv; charset=utf-8"
    assert "report_" in dl_csv.headers["content-disposition"]
    assert "FEEDBACK REPORT AUDIT" in dl_csv.text
    
    # Markdown format
    dl_md = client.get(f"/api/v1/download/{job_id}?format=markdown")
    assert dl_md.status_code == 200
    assert dl_md.headers["content-type"] == "text/markdown; charset=utf-8"
    assert "# Document Extraction Quality Audit Report" in dl_md.text
    
    # Excel format
    dl_xls = client.get(f"/api/v1/download/{job_id}?format=excel")
    assert dl_xls.status_code == 200
    assert dl_xls.headers["content-type"] == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    
    # Read back Excel sheets using pandas to verify integrity
    xls_sheets = pd.read_excel(io.BytesIO(dl_xls.content), sheet_name=None)
    assert "Summary" in xls_sheets
    assert "Issues & Suggestions" in xls_sheets
    summary_df = xls_sheets["Summary"]
    accuracy_row = summary_df[summary_df["Metric"] == "Extraction Accuracy (%)"]
    assert accuracy_row.iloc[0]["Value"] == 96.0


def test_chunking_service_extract_segments_with_mock_tables(tmp_path):
    """Verifies that ChunkingService extracts layout segments, filters intersections, and formats markdown tables."""
    from app.services.chunking_service import ChunkingService
    import fitz
    
    # 1. Create a real blank PDF to open
    pdf_path = tmp_path / "table_mock.pdf"
    doc = fitz.open()
    doc.new_page(width=500, height=500)
    doc.save(str(pdf_path))
    doc.close()
    
    svc = ChunkingService()
    
    # Mock find_tables and get_text
    mock_table = MagicMock()
    mock_table.rect = fitz.Rect(50, 50, 200, 150)
    mock_table.extract.return_value = [["Header1", "Header2"], ["Val1", "Val2"]]
    
    original_page_find_tables = fitz.Page.find_tables
    original_page_get_text = fitz.Page.get_text
    
    try:
        # Mock get_text("blocks") to return: (x0, y0, x1, y1, text, block_no, block_type)
        fitz.Page.get_text = lambda self, type="text": [
            (50, 300, 200, 350, "Outside Table Text", 0, 0),
            (60, 80, 120, 100, "Inside Table Selectable Text", 1, 0)
        ]
        fitz.Page.find_tables = lambda self: [mock_table]
        
        segments = svc.extract_segments(str(pdf_path))
        
        # Verify
        assert len(segments) == 2  # 1 text + 1 table
        
        # Chronological sort order: table is y0=50, text is y0=300
        assert segments[0].is_table is True
        assert "Header1" in segments[0].text
        assert segments[1].is_table is False
        assert "Outside Table Text" in segments[1].text
        
    finally:
        # Restore fitz methods
        fitz.Page.find_tables = original_page_find_tables
        fitz.Page.get_text = original_page_get_text


def test_openai_service_extraction_success():
    """Verifies that the legacy OpenAIService structures data successfully when returned."""
    from app.services.openai_service import OpenAIService
    from app.models.schemas import ReceiptExtraction
    
    svc = OpenAIService()
    svc.client = MagicMock()
    
    mock_receipt = ReceiptExtraction(merchant_name="Target", total_amount=25.50)
    
    mock_response = MagicMock()
    mock_response.choices[0].message.parsed = mock_receipt
    mock_response.choices[0].message.refusal = None
    
    svc.client.beta.chat.completions.parse.return_value = mock_response
    
    result = svc.extract_structured_data("test receipt text", ReceiptExtraction)
    
    assert result.merchant_name == "Target"
    assert result.total_amount == 25.50
    svc.client.beta.chat.completions.parse.assert_called_once()


def test_openai_service_extraction_refusal_failure():
    """Verifies that legacy OpenAIService raises AIExtractionException upon model refusals."""
    from app.services.openai_service import OpenAIService
    from app.models.schemas import ReceiptExtraction
    from app.core.exceptions import AIExtractionException
    
    svc = OpenAIService()
    svc.client = MagicMock()
    
    mock_response = MagicMock()
    mock_response.choices[0].message.parsed = None
    mock_response.choices[0].message.refusal = "Safety check failed"
    
    svc.client.beta.chat.completions.parse.return_value = mock_response
    
    with pytest.raises(AIExtractionException) as exc_info:
        svc.extract_structured_data("test receipt text", ReceiptExtraction)
        
    assert "OpenAI parsing refused" in str(exc_info.value)


def test_pdf_service_extract_text_ocr_error(tmp_path):
    """Verifies that PDFService writes error logs and processes metadata correctly if OCR fails."""
    from app.services.pdf_service import PDFService
    from app.services.ocr_service import OCRProvider
    
    class FaultyOCRProvider(OCRProvider):
        def perform_ocr(self, image_bytes: bytes) -> str:
            raise RuntimeError("OCR Engine Malfunction")
            
    # Write a blank PDF
    pdf_path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page(width=500, height=500)
    doc.save(str(pdf_path))
    doc.close()
    
    docs = PDFService.extract_text_from_file(str(pdf_path), ocr_provider=FaultyOCRProvider())
    assert len(docs) == 1
    assert docs[0].metadata["ocr_applied"] is False
    assert "OCR Engine Malfunction" in docs[0].metadata["ocr_error"]


def test_pdf_service_extract_text_corrupted_pdf(tmp_path):
    """Verifies that PDFService raises PDFParsingException if the file is corrupted."""
    from app.services.pdf_service import PDFService
    from app.core.exceptions import PDFParsingException
    
    # Write invalid garbage bytes to simulate corrupted PDF
    corrupted_path = tmp_path / "corrupted.pdf"
    with open(corrupted_path, "wb") as f:
        f.write(b"NOT_A_PDF_STREAM_GARBAGE_BYTES")
        
    with pytest.raises(PDFParsingException):
        PDFService.extract_text_from_file(str(corrupted_path))


def test_pdf_service_process_input_directory_invalid_dir():
    """Verifies process_input_directory raises NotADirectoryError for non-existent folders."""
    from app.services.pdf_service import PDFService
    
    with pytest.raises(NotADirectoryError):
        PDFService.process_input_directory("/non_existent_folder_path_xyz_123")


def test_pdf_service_process_input_directory_skips_failed_files(tmp_path):
    """Verifies process_input_directory skips failed extraction files and continues batch processing."""
    from app.services.pdf_service import PDFService
    import fitz
    
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    
    # PDF 1 is valid
    pdf_path1 = input_dir / "01_valid.pdf"
    doc = fitz.open()
    doc.new_page(width=100, height=100)
    doc.save(str(pdf_path1))
    doc.close()
    
    # PDF 2 is corrupted
    pdf_path2 = input_dir / "02_corrupted.pdf"
    with open(pdf_path2, "wb") as f:
        f.write(b"GARBAGE")
        
    # Should process valid file and skip corrupted file without crashing
    docs = PDFService.process_input_directory(str(input_dir))
    assert len(docs) == 1
    assert docs[0].filename == "01_valid.pdf"


def test_validation_engine_rule_exceptions():
    """Verifies validation rule exception fallbacks for date ranges, numeric ranges, and crashing custom rules."""
    from app.services.validation_engine import (
        ValidationEngine,
        ValidationRule,
        DateRangeRule,
        NumericRangeRule,
        CustomCallableRule
    )
    
    # 1. Date format parse failure
    rule_date = DateRangeRule("issue", "due")
    assert rule_date._parse_date("invalid-date-format") is None
    
    # 2. Numeric range non-numeric cast failure
    rule_num = NumericRangeRule("price")
    errors = rule_num.validate({"price": [100.0]})  # passing list, which raises TypeError
    assert len(errors) == 1
    assert errors[0].error_code == "INVALID_NUMERIC_TYPE"
    
    # 3. Rule crash recovery validation
    def crashing_validator(data):
        raise RuntimeError("Unexpected DB Crash")
        
    engine = ValidationEngine()
    engine.register_rule(CustomCallableRule(crashing_validator))
    report = engine.validate({})
    
    assert report.is_valid is False
    assert len(report.errors) == 1
    assert report.errors[0].error_code == "CUSTOM_RULE_FAILED"
    assert "Unexpected DB Crash" in report.errors[0].message
    
    # 4. Engine outer recovery crash validation
    class CrashingRule(ValidationRule):
        def validate(self, data):
            raise RuntimeError("Database Connection Error")
            
    engine2 = ValidationEngine()
    engine2.register_rule(CrashingRule())
    report2 = engine2.validate({})
    
    assert report2.is_valid is False
    assert len(report2.errors) == 1
    assert report2.errors[0].error_code == "RULE_CRASH"
    assert "Database Connection Error" in report2.errors[0].message



def test_data_service_vars_fallback():
    """Verifies that DataService.items_to_dataframe falls back to object vars conversion if model_dump is missing."""
    from app.services.data_service import DataService
    
    class CustomItem:
        def __init__(self, description, total_amount):
            self.description = description
            self.total_amount = total_amount
            
    items = [CustomItem("Consulting", 500.0)]
    df = DataService.items_to_dataframe(items)
    
    assert len(df) == 1
    assert df.iloc[0]["description"] == "Consulting"
    assert df.iloc[0]["total_amount"] == 500.0


def test_data_service_exception_handling():
    """Verifies that DataService captures Pandas arithmetic crashes and handles recovery gracefully."""
    from app.services.data_service import DataService
    
    # Passing a list that will raise a TypeError in Pandas during math execution
    invalid_items = [{"quantity": [1, 2], "unit_price": [10, 20]}]
    analysis = DataService.analyze_invoice_financials(
        line_items=invalid_items,
        subtotal=100.0,
        tax_amount=10.0,
        total_amount=110.0
    )
    
    # Verify that it caught the exception and returned default values without crashing
    assert analysis["calculated_subtotal"] == 0.0
    assert analysis["calculated_total"] == 0.0











