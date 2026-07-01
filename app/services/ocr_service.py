import io
from abc import ABC, abstractmethod
from typing import Optional
from PIL import Image
import pytesseract

from app.config import settings
from app.core.logging_config import logger
from app.core.exceptions import OCREngineException


class OCRProvider(ABC):
    """Abstract Base Class for OCR engine providers to ensure swappability."""

    @abstractmethod
    def perform_ocr(self, image_bytes: bytes) -> str:
        """
        Performs OCR on raw image bytes.
        
        Args:
            image_bytes: Binary bytes of the image (PNG/JPEG).
            
        Returns:
            Extracted text content.
            
        Raises:
            OCREngineException: If the OCR processing fails.
        """
        pass


class TesseractOCR(OCRProvider):
    """Local OCR provider using open-source Tesseract OCR engine."""

    def __init__(self):
        # Configure custom tesseract executable path if defined in settings
        if settings.TESSERACT_CMD:
            logger.info(f"Configuring custom Tesseract binary path: {settings.TESSERACT_CMD}")
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

    def perform_ocr(self, image_bytes: bytes) -> str:
        logger.info("Executing Tesseract OCR on image bytes")
        try:
            image = Image.open(io.BytesIO(image_bytes))
            text = pytesseract.image_to_string(image)
            return text
        except pytesseract.TesseractNotFoundError as e:
            msg = (
                "Tesseract binary is not installed or not found on system PATH. "
                "Please install Tesseract on your system or specify the command path "
                "via TESSERACT_CMD environment variable. "
                f"Error details: {str(e)}"
            )
            logger.error(msg)
            raise OCREngineException(msg)
        except Exception as e:
            msg = f"Unexpected error during Tesseract OCR execution: {str(e)}"
            logger.error(msg, exc_info=True)
            raise OCREngineException(msg)


class AzureOCR(OCRProvider):
    """Cloud OCR provider using Azure AI Document Intelligence (Future Implementation)."""

    def perform_ocr(self, image_bytes: bytes) -> str:
        logger.warning("AzureOCR.perform_ocr is not yet implemented.")
        raise NotImplementedError(
            "AzureOCR is a future extension. To use it, configure credentials "
            "and implement API calls using azure-ai-formrecognizer."
        )


class GoogleOCR(OCRProvider):
    """Cloud OCR provider using Google Cloud Vision API (Future Implementation)."""

    def perform_ocr(self, image_bytes: bytes) -> str:
        logger.warning("GoogleOCR.perform_ocr is not yet implemented.")
        raise NotImplementedError(
            "GoogleOCR is a future extension. To use it, configure credentials "
            "and implement API calls using google-cloud-vision."
        )


class OCRFactory:
    """Factory class to create and configure OCR providers dynamically."""

    @staticmethod
    def get_provider(provider_name: Optional[str] = None) -> OCRProvider:
        """
        Instantiates an OCR provider based on the provider name.
        Defaults to the configured provider in Settings if not specified.
        """
        provider_key = (provider_name or settings.OCR_PROVIDER).lower().strip()
        logger.info(f"Instantiating OCR provider for: {provider_key}")

        if provider_key == "tesseract":
            return TesseractOCR()
        elif provider_key == "azure":
            return AzureOCR()
        elif provider_key == "google":
            return GoogleOCR()
        else:
            msg = f"Unsupported OCR provider: {provider_key}. Supported values: tesseract, azure, google"
            logger.error(msg)
            raise ValueError(msg)
