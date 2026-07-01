from dotenv import load_dotenv
# Load environment variables first before other imports depend on settings
load_dotenv()

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.core.logging_config import logger
from app.core.exceptions import DocumentExtractionException
from app.api.routes import router as api_router

app = FastAPI(
    title="AI Document Extraction API",
    description=(
        "Production-ready FastAPI service for extracting structured fields "
        "from PDF documents (invoices, receipts) using OpenAI Structured Outputs and PyMuPDF."
    ),
    version="0.1.0"
)

# Set up CORS middleware for development/production flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception handlers mapping custom domain exceptions to FastAPI responses
@app.exception_handler(DocumentExtractionException)
async def document_extraction_exception_handler(request: Request, exc: DocumentExtractionException):
    logger.error(f"Extraction error captured by middleware: {exc.detail} (Status: {exc.status_code})")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "ExtractionError", "detail": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled system error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "ServerError", "detail": "An internal system error occurred."}
    )

# Include API routes
app.include_router(api_router, prefix="/api/v1", tags=["Extraction"])

@app.get("/")
async def root():
    return {
        "message": "Welcome to the AI Document Extraction API",
        "docs_url": "/docs",
        "health_check": "/api/v1/health"
    }

if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting server in {settings.APP_ENV} mode")
    uvicorn.run("app.main:app", host="0.0.0.0", port=settings.APP_PORT, reload=(settings.APP_ENV == "development"))
