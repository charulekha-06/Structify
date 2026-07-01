# Production-Ready AI Document Extraction System

A clean, production-grade document extraction API using **FastAPI**, **OpenAI Structured Outputs**, **PyMuPDF**, **OCR (Tesseract/Swappable)**, and **Pandas**. 

This system parses raw text from uploaded PDF documents and maps the data to validated, strictly-typed Pydantic schemas (e.g., invoices, receipts) via OpenAI's GPT models. If a PDF has no selectable text, it renders pages as images in-memory and executes OCR automatically.

---

## Architecture & Code Structure

The project follows a clean, layered architectural pattern, segregating routing, parsing logic, model definitions, and utility operations:

```
scripbox/
├── README.md               # Setup and API documentation
├── requirements.txt        # pinned dependencies
├── .env.example            # Environment template config
└── app/
    ├── __init__.py
    ├── main.py             # FastAPI App configuration & startup entry point
    ├── config.py           # Application settings loaded via pydantic-settings
    ├── core/
    │   ├── logging_config.py # Structured logging configuration
    │   └── exceptions.py     # Clean custom domain-level HTTP exceptions (e.g., OCREngineException)
    ├── models/
    │   └── schemas.py      # Target schemas (Invoice, Receipt, Document representation)
    ├── services/
    │   ├── pdf_service.py  # Text parsing, image rendering, directory scanner, and OCR integration
    │   ├── ocr_service.py  # Abstract OCRProvider, TesseractOCR implementation, and Cloud OCR stubs
    │   ├── openai_service.py # OpenAI structured schema parsing interface
    │   └── data_service.py # Data structure validation and metrics leveraging Pandas
    └── api/
        ├── dependencies.py # API service injection utilities
        └── routes.py       # API endpoints (Health, Extract)
```

---

## Technical Specifications & Stack

- **Python 3.12**: Utilizing modern typing patterns and standard library optimizations.
- **FastAPI**: Handles high-performance asynchronous HTTP requests, request body parsing, and automatic Swagger docs.
- **PyMuPDF (`fitz`)**: Fast PDF parser used to extract raw text, page statistics, and render image pixmaps in-memory.
- **OCR Engine**: Swappable Object-Oriented design featuring an abstract `OCRProvider` base class. Integrates `TesseractOCR` and includes stubs for future cloud vendors (`AzureOCR`, `GoogleOCR`).
- **OpenAI API (Beta Parse)**: Integrates native structured outputs (`beta.chat.completions.parse`) guaranteeing full schema compliance of extracted keys.
- **Pydantic v2**: Handles configuration, target schemas, and request/response serialization.
- **Pandas**: Performs post-extraction calculations on line items, aggregates financials, and analyzes discrepancies.
- **python-dotenv**: Loads environmental keys dynamically.

---

## Installation & Setup

### 1. Prerequisites
- Python 3.12 installed on your machine.
- An OpenAI API Key with access to `gpt-4o-mini` or compatible models.
- **Tesseract OCR Binary** (Optional, required for OCR):
  - macOS: `brew install tesseract`
  - Linux: `sudo apt-get install tesseract-ocr`

### 2. Set Up Virtual Environment
```bash
python3.12 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configuration
Clone `.env.example` to `.env` and fill in your details:
```bash
cp .env.example .env
```
Open `.env` and set:
- `OPENAI_API_KEY`: Your real OpenAI API Key.
- `OPENAI_MODEL`: Defaults to `gpt-4o-mini` (recommended).
- `OCR_PROVIDER`: Defaults to `tesseract`. Options: `tesseract`, `azure`, `google`.
- `TESSERACT_CMD`: (Optional) Absolute path to the Tesseract binary if not on system PATH.

---

## Running the Application

Start the web server locally using Uvicorn:
```bash
uvicorn app.main:app --reload --port 8000
```
Once running, you can access:
- **Interactive API Docs (Swagger UI)**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Service Health Check**: [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)

---

## Running Tests

Execute the unit/integration test suite:
```bash
PYTHONPATH=. pytest tests/test_extraction.py
```
This tests:
1. Parsing selectable text from PDF documents using dynamic memory-resident PDFs.
2. Checking mathematical financial discrepancies on line items using Pandas.
3. Swapping OCR providers via the OCR Factory and executing stubs.
4. Simulating OCR processes on blank pages with Mock OCR providers.
5. Handling missing Tesseract binaries.
6. Mocking OpenAI integrations on FastAPI router endpoints.
