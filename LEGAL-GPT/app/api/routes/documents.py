from __future__ import annotations

import tempfile
from pathlib import Path
from datetime import datetime, timezone

import aiofiles
from fastapi import APIRouter, Depends, File, UploadFile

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
)
from app.core.logging_config import get_logger
from app.models.schemas import IngestResponse
from app.utils.helpers import validate_pdf_extension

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
    Upload a legal PDF and run the full ingestion pipeline:
    PDF -> extract -> clean -> chunk -> embed -> store
    """

    # 1. Validate filename
    if not file.filename:
        raise PDFFileError(detail="No filename provided.")
    if not validate_pdf_extension(file.filename):
        raise PDFFileError(detail=f"Unsupported file type: {file.filename}")

    logger.info("document_upload_started", filename=file.filename)

    # 2. Read bytes safely
    file_bytes = await _read_upload(file)

    # 3. PDF Extraction
    doc = pdf_service.extract_from_bytes(file_bytes, filename=file.filename)

    # 4. Text Cleaning
    pages_dicts = [
        {"page_number": p.page_number, "text": p.text}
        for p in doc.pages
    ]
    cleaned_pages = cleaner.clean_pages(pages_dicts)

    # 5. Chunking (This defines the `chunks` variable!)
    chunks = chunker.chunk_pages(cleaned_pages, document_name=file.filename)

    # 6. Embedding
    embeddings = embedder.embed([c.text for c in chunks])

    # 7. Store in Vector DB
    vdb.upsert_chunks(chunks, embeddings)

    # 8. Count chunks per page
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
        ingested_at=datetime.now(timezone.utc),
    )


async def _read_upload(upload: UploadFile) -> bytes:
    from config.settings import get_settings

    settings = get_settings()
    max_bytes = settings.MAX_PDF_SIZE_MB * 1024 ** 2

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp_path = Path(tmp.name)

    try:
        async with aiofiles.open(tmp_path, "wb") as f:
            while chunk := await upload.read(1024 * 1024):
                await f.write(chunk)

        if tmp_path.stat().st_size > max_bytes:
            raise PDFTooLargeError(
                detail=f"File exceeds {settings.MAX_PDF_SIZE_MB} MB limit"
            )

        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        tmp_path.unlink(missing_ok=True)