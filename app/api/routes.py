import io
import os
import shutil
import time
import uuid
from typing import Literal, List
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, status, BackgroundTasks
from fastapi.responses import StreamingResponse

from app.core.logging_config import logger
from app.core.exceptions import DocumentExtractionException
from app.models.schemas import (
    ExtractionResponse, 
    ExtractionMetadata, 
    InvoiceExtraction, 
    ReceiptExtraction,
    FeedbackInput
)
from app.api.dependencies import get_pdf_service, get_openai_service, get_data_service
from app.services.pdf_service import PDFService
from app.services.openai_service import OpenAIService
from app.services.data_service import DataService
from app.services.job_manager import JobManagerService
from app.services.batch_processor import BatchProcessorService
from app.services.feedback_generator import FeedbackGeneratorService

router = APIRouter()


@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Simple check to verify the service is running."""
    return {"status": "healthy", "timestamp": time.time()}


@router.post(
    "/extract", 
    response_model=ExtractionResponse, 
    status_code=status.HTTP_200_OK,
    summary="Extract structured data from a PDF document",
    description="Upload a PDF invoice or receipt, parse it, and use AI to output validated, structured fields."
)
async def extract_document(
    file: UploadFile = File(..., description="The PDF document file to extract data from"),
    schema_type: Literal["invoice", "receipt"] = Form(..., description="The target schema for extraction"),
    pdf_service: PDFService = Depends(get_pdf_service),
    openai_service: OpenAIService = Depends(get_openai_service),
    data_service: DataService = Depends(get_data_service)
):
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        logger.warning(f"Uploaded file '{file.filename}' is not a PDF")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only PDF files are supported."
        )

    start_time = time.time()
    
    try:
        logger.info(f"Received request to extract {schema_type} from file: {file.filename}")
        
        # Read file bytes
        file_bytes = await file.read()
        
        # 1. Parse PDF using PyMuPDF
        extracted_text, parse_metadata = pdf_service.extract_text_from_bytes(file_bytes)
        
        # 2. Select target schema and execute OpenAI extraction
        target_schema = InvoiceExtraction if schema_type == "invoice" else ReceiptExtraction
        structured_data = openai_service.extract_structured_data(extracted_text, target_schema)
        
        # Convert schema to dict representation
        response_data = structured_data.model_dump()
        
        # 3. Post-process / validate using pandas if invoice
        if schema_type == "invoice":
            financials_analysis = data_service.analyze_invoice_financials(
                line_items=structured_data.line_items,
                subtotal=structured_data.subtotal,
                tax_amount=structured_data.tax_amount,
                total_amount=structured_data.total_amount
            )
            # Inject analysis metadata/results under a validation section
            response_data["_financial_validation"] = financials_analysis

        # Calculate metrics
        end_time = time.time()
        elapsed_time = round(end_time - start_time, 3)
        
        metadata = ExtractionMetadata(
            page_count=parse_metadata["page_count"],
            character_count=parse_metadata["character_count"],
            processing_time_sec=elapsed_time
        )
        
        logger.info(f"Extraction for {file.filename} completed in {elapsed_time}s")
        return ExtractionResponse(
            schema_type=schema_type,
            data=response_data,
            metadata=metadata
        )

    except DocumentExtractionException as e:
        # Standard exceptions already have correct HTTP status codes
        raise e
    except Exception as e:
        logger.error(f"Unexpected error during extraction workflow: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during processing: {str(e)}"
        )
    finally:
        await file.close()


async def run_batch_processing_job(job_id: str, schema_type: str, ocr_provider=None):
    """Background task function to process a batch of PDFs concurrently."""
    job_manager = JobManagerService()
    try:
        # Resolve target schema
        if schema_type == "invoice":
            from app.models.schemas import InvoiceExtraction
            schema = InvoiceExtraction
        else:
            from app.models.schemas import ReceiptExtraction
            schema = ReceiptExtraction
            
        input_dir = f"uploads/{job_id}"
        output_dir = f"outputs/{job_id}"
        
        processor = BatchProcessorService(ocr_provider=ocr_provider)
        report = await processor.process_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            schema=schema
        )
        
        job_manager.update_job_status(job_id, "COMPLETED", report=report)
        
    except Exception as e:
        logger.error(f"Background Job '{job_id}' crashed: {str(e)}", exc_info=True)
        job_manager.update_job_status(job_id, "FAILED", error_message=str(e))


@router.post(
    "/upload", 
    status_code=status.HTTP_201_CREATED,
    summary="Upload multiple PDF files for batch processing",
    description="Uploads a list of PDFs, creates a secure partitioned directory, and returns a unique job_id."
)
async def upload_files(files: List[UploadFile] = File(..., description="List of PDF files to batch process")):
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No files uploaded.")
        
    job_id = str(uuid.uuid4())
    upload_dir = f"uploads/{job_id}"
    os.makedirs(upload_dir, exist_ok=True)
    
    saved_count = 0
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            logger.warning(f"File '{file.filename}' rejected: only PDFs allowed in batch.")
            continue
        
        # Security: Prevent path traversal by extracting basename
        safe_filename = os.path.basename(file.filename)
        file_path = os.path.join(upload_dir, safe_filename)
        
        try:
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_count += 1
        finally:
            await file.close()
        
    if saved_count == 0:
        if os.path.exists(upload_dir):
            shutil.rmtree(upload_dir)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="No valid PDF files were uploaded."
        )
        
    JobManagerService().create_job(job_id, saved_count)
    return {
        "job_id": job_id,
        "status": "PENDING",
        "files_uploaded": saved_count
    }


@router.post(
    "/process", 
    status_code=status.HTTP_202_ACCEPTED,
    summary="Initiate asynchronous batch document extraction",
    description="Triggers the background execution runner to extract data from uploaded files."
)
async def process_job(
    job_id: str = Form(..., description="The unique UUID representing the uploaded batch job"),
    schema_type: Literal["invoice", "receipt"] = Form(..., description="Schema context to apply for LLM structuring"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    pdf_service: PDFService = Depends(get_pdf_service)
):
    job_manager = JobManagerService()
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job ID not found.")
        
    if job["status"] != "PENDING":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail=f"Job is already in status '{job['status']}'."
        )
        
    ocr_provider = pdf_service.ocr_provider if hasattr(pdf_service, "ocr_provider") else None
    
    background_tasks.add_task(
        run_batch_processing_job,
        job_id,
        schema_type,
        ocr_provider
    )
    
    job_manager.update_job_status(job_id, "PROCESSING")
    return {
        "job_id": job_id,
        "status": "PROCESSING",
        "message": "Background batch processing initiated."
    }


@router.get(
    "/status/{job_id}",
    summary="Retrieve asynchronous batch process logs and status",
    description="Polls execution statistics, progression ratios, and reports run results."
)
async def get_job_status(job_id: str):
    job = JobManagerService().get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job ID not found.")
    return job


@router.get(
    "/download/{job_id}",
    summary="Download aggregated batch feedback report",
    description="Delivers summary metrics and extraction issues as JSON, CSV, Excel, or Markdown files."
)
async def download_job_report(
    job_id: str,
    format: Literal["json", "csv", "excel", "markdown"] = "json"
):
    job = JobManagerService().get_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job ID not found.")
        
    if job["status"] != "COMPLETED":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Report download unavailable. Job status is '{job['status']}'."
        )
        
    report = job["report"]
    
    # Construct a FeedbackInput for report packaging
    feedback_input = FeedbackInput(
        processing_time_sec=report.average_processing_time_sec * report.successful_pdfs,
        pages_processed=report.successful_pdfs,
        rows_processed=report.successful_pdfs,
        validation_summary={"status": "SUCCESS" if report.failed_pdfs == 0 else "FAILED"},
        extraction_accuracy=report.average_confidence * 100,
        errors=[] if report.failed_pdfs == 0 else [f"Failed to process {report.failed_pdfs} documents."],
        warnings=[],
        suggestions=["Ensure documents are clear for OCR scan if confidence was low."]
    )
    
    if format == "json":
        content = FeedbackGeneratorService.generate_json_report(feedback_input)
        return StreamingResponse(
            io.BytesIO(content.encode("utf-8")),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename=report_{job_id}.json"}
        )
    elif format == "csv":
        content = FeedbackGeneratorService.generate_csv_report(feedback_input)
        return StreamingResponse(
            io.BytesIO(content.encode("utf-8")),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=report_{job_id}.csv"}
        )
    elif format == "markdown":
        content = FeedbackGeneratorService.generate_markdown_report(feedback_input)
        return StreamingResponse(
            io.BytesIO(content.encode("utf-8")),
            media_type="text/markdown",
            headers={"Content-Disposition": f"attachment; filename=report_{job_id}.md"}
        )
    elif format == "excel":
        excel_bytes = FeedbackGeneratorService.generate_excel_report(feedback_input)
        return StreamingResponse(
            io.BytesIO(excel_bytes),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename=report_{job_id}.xlsx"}
        )

