import asyncio
import glob
import os
import time
from datetime import datetime, timezone
from typing import Type, List, Dict, Any, Optional
from pydantic import BaseModel

from app.core.logging_config import logger
from app.models.schemas import BatchSummaryReport, LLMExtractedOutput
from app.services.pdf_service import PDFService
from app.services.llm_extraction_service import LLMExtractionService


class BatchProcessorService:
    """Service to process a directory of PDFs concurrently, limit rate limits, retry errors, and summarize runs."""

    def __init__(self, ocr_provider: Optional[Any] = None):
        self.ocr_provider = ocr_provider
        self.llm_service = LLMExtractionService()

    async def process_batch(
        self,
        input_dir: str,
        output_dir: str,
        schema: Type[BaseModel],
        max_concurrency: int = 3,
        max_retries: int = 2
    ) -> BatchSummaryReport:
        """
        Processes all PDF files in the input folder concurrently up to max_concurrency.
        Saves individual JSON outputs to output_dir, retries failures, and aggregates a master report.
        """
        logger.info(f"Starting batch process: input_dir={input_dir}, output_dir={output_dir}, max_concurrency={max_concurrency}")
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        pdf_paths = glob.glob(os.path.join(input_dir, "*.pdf"))
        pdf_paths.sort()
        
        total_pdfs = len(pdf_paths)
        successful_pdfs = 0
        failed_pdfs = 0
        total_processing_time = 0.0
        confidence_scores = []
        validation_stats = {"SUCCESS": 0, "FAILED": 0}
        
        # Concurrency control semaphore
        semaphore = asyncio.Semaphore(max_concurrency)

        async def process_single_file(pdf_path: str):
            nonlocal successful_pdfs, failed_pdfs, total_processing_time
            file_name = os.path.basename(pdf_path)
            
            async with semaphore:
                logger.info(f"Acquired semaphore. Processing file: {file_name}")
                start_time = time.time()
                attempt = 0
                success = False
                
                while attempt <= max_retries and not success:
                    attempt += 1
                    try:
                        # 1. Read/OCR PDF. PyMuPDF is blocking/CPU bound, run in loop default executor
                        loop = asyncio.get_running_loop()
                        docs = await loop.run_in_executor(
                            None,
                            PDFService.extract_text_from_file,
                            pdf_path,
                            self.ocr_provider
                        )
                        
                        combined_text = "\n".join([doc.text for doc in docs])
                        
                        # 2. Extract structured data using LLMExtractionService
                        # OpenAI HTTP completions call is synchronous, run in executor
                        extracted_output = await loop.run_in_executor(
                            None,
                            self.llm_service.extract_from_chunk,
                            combined_text,
                            schema
                        )
                        
                        # 3. Save individual output separately
                        output_file_name = f"{os.path.splitext(file_name)[0]}_extracted.json"
                        output_path = os.path.join(output_dir, output_file_name)
                        
                        with open(output_path, "w") as f:
                            f.write(extracted_output.model_dump_json(indent=2))
                            
                        # Record statistics
                        processing_time = time.time() - start_time
                        
                        successful_pdfs += 1
                        total_processing_time += processing_time
                        confidence_scores.append(extracted_output.confidence_score)
                        
                        # Simple validation summary statistic mapping
                        status = "SUCCESS" if not extracted_output.missing_fields else "FAILED"
                        validation_stats[status] += 1
                            
                        success = True
                        logger.info(f"Successfully finished processing {file_name} in {round(processing_time, 2)}s on attempt {attempt}")
                        
                    except Exception as e:
                        logger.error(f"Attempt {attempt} failed for PDF '{file_name}': {str(e)}", exc_info=True)
                        if attempt <= max_retries:
                            # Exponential backoff sleep
                            await asyncio.sleep(2 ** attempt * 0.1)
                        else:
                            failed_pdfs += 1
                            logger.error(f"All retries exhausted for PDF '{file_name}'. Processing failed.")

        # Run tasks concurrently using asyncio.gather
        tasks = [process_single_file(path) for path in pdf_paths]
        if tasks:
            await asyncio.gather(*tasks)
            
        avg_processing_time = (total_processing_time / successful_pdfs) if successful_pdfs > 0 else 0.0
        avg_confidence = (sum(confidence_scores) / len(confidence_scores)) if confidence_scores else 0.0
        
        logger.info(f"Batch execution finished: Total={total_pdfs}, Success={successful_pdfs}, Failed={failed_pdfs}")
        
        return BatchSummaryReport(
            total_pdfs=total_pdfs,
            successful_pdfs=successful_pdfs,
            failed_pdfs=failed_pdfs,
            average_processing_time_sec=round(avg_processing_time, 3),
            average_confidence=round(avg_confidence, 3),
            validation_statistics=validation_stats,
            timestamp=datetime.now(timezone.utc).isoformat()
        )
