from fastapi import HTTPException, status

class DocumentExtractionException(HTTPException):
    """Base exception for all document extraction errors."""
    def __init__(self, detail: str, status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR):
        super().__init__(status_code=status_code, detail=detail)


class PDFParsingException(DocumentExtractionException):
    """Raised when PDF parser fails to extract text or metadata."""
    def __init__(self, detail: str):
        super().__init__(
            detail=f"PDF Parsing Failed: {detail}",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        )


class AIExtractionException(DocumentExtractionException):
    """Raised when OpenAI structured extraction fails."""
    def __init__(self, detail: str):
        super().__init__(
            detail=f"AI Structured Extraction Failed: {detail}",
            status_code=status.HTTP_502_BAD_GATEWAY
        )


class OCREngineException(DocumentExtractionException):
    """Raised when an OCR engine operation fails."""
    def __init__(self, detail: str):
        super().__init__(
            detail=f"OCR Engine Operation Failed: {detail}",
            status_code=status.HTTP_502_BAD_GATEWAY
        )

