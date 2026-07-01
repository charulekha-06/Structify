import os
import fitz  # PyMuPDF
from typing import Dict, Any, Tuple, List, Optional
from app.core.logging_config import logger
from app.core.exceptions import PDFParsingException
from app.models.schemas import Document


class PDFService:
    """Service to handle reading and extracting text/metadata from PDF documents."""

    @staticmethod
    def extract_text_from_bytes(file_bytes: bytes) -> Tuple[str, Dict[str, Any]]:
        """
        Parses PDF file bytes and extracts text.
        
        Args:
            file_bytes: Raw binary bytes of the uploaded PDF file.
            
        Returns:
            A tuple of (extracted_text, metadata_dict) where metadata_dict has pages and character count.
        """
        try:
            logger.info("Opening PDF document from byte stream")
            with fitz.open(stream=file_bytes, filetype="pdf") as doc:
                page_count = len(doc)
                logger.info(f"Successfully opened PDF with {page_count} pages")
                
                extracted_text_list = []
                char_count = 0
                
                for i, page in enumerate(doc):
                    page_text = page.get_text()
                    extracted_text_list.append(f"--- Page {i + 1} ---\n{page_text}")
                    char_count += len(page_text)
                
                full_text = "\n".join(extracted_text_list)
                
                metadata = {
                    "page_count": page_count,
                    "character_count": char_count,
                }
                
                logger.info(f"PDF parsed successfully: {char_count} characters extracted across {page_count} pages")
                return full_text, metadata
            
        except Exception as e:
            logger.error(f"Error parsing PDF bytes: {str(e)}", exc_info=True)
            raise PDFParsingException(str(e))

    @staticmethod
    def extract_text_from_file(file_path: str, ocr_provider: Optional[Any] = None) -> List[Document]:
        """
        Parses a local PDF file, checks for selectable text on each page,
        and returns a list of Document objects. If a page has no text,
        converts the page to an image and runs OCR.
        
        Args:
            file_path: Absolute path to the PDF file on the local filesystem.
            ocr_provider: Optional custom OCRProvider instance. Defaults to configured provider.
            
        Returns:
            A list of Document objects (one per page).
        """
        if not os.path.exists(file_path):
            logger.error(f"PDF file does not exist: {file_path}")
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        filename = os.path.basename(file_path)
        size_bytes = os.path.getsize(file_path)
        logger.info(f"File Loaded: '{filename}' ({size_bytes} bytes) path={file_path}")
        
        # Resolve OCR provider if not provided
        if ocr_provider is None:
            from app.services.ocr_service import OCRFactory
            ocr_provider = OCRFactory.get_provider()
            
        try:
            with fitz.open(file_path) as doc:
                documents = []
                
                for i, page in enumerate(doc):
                    page_number = i + 1
                    text = page.get_text()
                    
                    # Check for selectable text
                    has_selectable_text = bool(text.strip())
                    requires_ocr = not has_selectable_text
                    
                    page_metadata = {
                        "width": page.rect.width,
                        "height": page.rect.height,
                        "rotation": page.rotation,
                        "ocr_applied": False
                    }
                    
                    if requires_ocr:
                        logger.warning(
                            f"Page {page_number} of '{filename}' contains no selectable text. "
                            f"Running OCR via {ocr_provider.__class__.__name__}..."
                        )
                        
                        try:
                            logger.info(f"OCR Started: Page {page_number} of '{filename}' using {ocr_provider.__class__.__name__}")
                            
                            # Render page page to image bytes (PNG format)
                            pix = page.get_pixmap()
                            image_bytes = pix.tobytes("png")
                            
                            # Execute OCR using the injected provider
                            ocr_text = ocr_provider.perform_ocr(image_bytes)
                            text = ocr_text
                            
                            # Verify if OCR was able to extract characters
                            has_ocr_text = bool(text.strip())
                            requires_ocr = not has_ocr_text
                            
                            page_metadata["ocr_applied"] = True
                            page_metadata["ocr_provider"] = ocr_provider.__class__.__name__
                            logger.info(
                                f"OCR Completed: Page {page_number} of '{filename}' using {ocr_provider.__class__.__name__}. "
                                f"Extracted {len(text)} characters."
                            )
                            
                        except Exception as ocr_error:
                            logger.error(
                                f"OCR processing failed for Page {page_number} of '{filename}': {str(ocr_error)}"
                            )
                            page_metadata["ocr_error"] = str(ocr_error)
                    
                    documents.append(
                        Document(
                            filename=filename,
                            page_number=page_number,
                            text=text,
                            requires_ocr=requires_ocr,
                            metadata=page_metadata
                        )
                    )
                    
                logger.info(f"Finished processing file: {filename}. Extracted {len(documents)} pages.")
                return documents
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF file '{file_path}': {str(e)}", exc_info=True)
            raise PDFParsingException(str(e))

    @staticmethod
    def process_input_directory(directory_path: str, ocr_provider: Optional[Any] = None) -> List[Document]:
        """
        Scans an input directory, reads every PDF file, and extracts text or marks for OCR.
        
        Args:
            directory_path: Absolute path to the input directory.
            ocr_provider: Optional custom OCRProvider instance.
            
        Returns:
            A flat list of Document objects representing all pages from all PDFs in the folder.
        """
        if not os.path.isdir(directory_path):
            logger.error(f"Provided path is not a directory: {directory_path}")
            raise NotADirectoryError(f"Provided path is not a directory: {directory_path}")

        logger.info(f"Scanning input directory: {directory_path}")
        all_documents = []
        
        try:
            # Find and sort all PDF files in the directory
            pdf_files = sorted([
                f for f in os.listdir(directory_path) 
                if f.lower().endswith(".pdf")
            ])
            
            logger.info(f"Found {len(pdf_files)} PDF files in directory.")
            
            for pdf_file in pdf_files:
                file_path = os.path.join(directory_path, pdf_file)
                try:
                    docs = PDFService.extract_text_from_file(file_path, ocr_provider=ocr_provider)
                    all_documents.extend(docs)
                except Exception as file_error:
                    # Log error but continue scanning remaining files in production
                    logger.error(f"Skipping file '{pdf_file}' due to extraction error: {str(file_error)}")
                    
            logger.info(f"Directory scanning complete. Extracted {len(all_documents)} total pages.")
            return all_documents
            
        except Exception as e:
            logger.error(f"Failed to process directory '{directory_path}': {str(e)}", exc_info=True)
            raise PDFParsingException(str(e))

