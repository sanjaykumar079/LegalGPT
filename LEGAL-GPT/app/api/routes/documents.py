# app/api/routes/documents.py (partial)

from __future__ import annotations

import tempfile
from pathlib import Path

import aiofiles
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse

from app.api.dependencies import (
    get_chunking_service,
    get_embedding_service,
    get_pdf_service,
    get_text_cleaning_service,
    get_vector_db_service,
)
from app.core.exceptions import (
    PDFFileError,
    PDFTooLargeError,
    PDFTooManyPagesError,
)
from app.core.logging_config import get_logger
from app.models.schemas import IngestResponse
from app.utils.helpers import validate_pdf_extension
from config.settings import get_settings
from datetime import datetime, timezone  # 👈 ADD THIS IMPORT

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

@router.post("/upload", response_model=IngestResponse)
async def upload_and_ingest(
    file: UploadFile = File(...),
    pdf_service=Depends(get_pdf_service),
    cleaner=Depends(get_text_cleaning_service),
    chunker=Depends(get_chunking_service),
    embedder=Depends(get_embedding_service),
    vdb=Depends(get_vector_db_service),
):
    """
    Upload a legal PDF and run the full ingestion pipeline.
    """
    # ... [validation code remains the same] ...

    # ... [pipeline execution] ...

    # Build response with ingested_at timestamp
    chunks_per_page: dict[int, int] = {}
    for c in chunks:
        chunks_per_page[c.page_number] = (
            chunks_per_page.get(c.page_number, 0) + 1
        )

    logger.info(
        "document_ingestion_complete",
        filename=file.filename,
        pages=doc.total_pages,
        chunks=len(chunks),
    )

    return IngestResponse(
        document_name=file.filename,
        total_pages=doc.total_pages,
        total_chunks=len(chunks),
        chunks_per_page=chunks_per_page,
        ingested_at=datetime.now(timezone.utc),  # 👈 FIXED LINE
    )