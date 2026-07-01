from app.services.pdf_service import PDFService
from app.services.openai_service import OpenAIService
from app.services.data_service import DataService

def get_pdf_service() -> PDFService:
    """Dependency provider for PDF parsing service."""
    return PDFService()

def get_openai_service() -> OpenAIService:
    """Dependency provider for OpenAI extraction service."""
    return OpenAIService()

def get_data_service() -> DataService:
    """Dependency provider for Pandas post-processing service."""
    return DataService()
