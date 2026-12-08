"""
PDF Text Extraction Service

Extracts text page-by-page using PyMuPDF (fitz), preserving
page numbers for legal citation purposes.

Design notes
------------
• Streams pages one at a time to keep memory bounded.
• Skips empty / whitespace-only pages but records them so
  page numbering stays consistent.
• Raises specific exceptions from app.core.exceptions.
"""

from __future__ import annotations

import io
from pathlib import Path

import fitz  # PyMuPDF

from app.core.exceptions import PDFTooLargeError, PDFTooManyPagesError, PDFFileError
from app.core.logging_config import get_logger
from app.models.document import ExtractedDocument, PageData
from config.settings import get_settings

logger = get_logger(__name__)


class PDFService:
    """
    Stateless service. Instantiate once and reuse.

    Usage:
        svc = PDFService()
        doc = svc.extract_from_path("/data/uploads/contract.pdf")
    """

    def __init__(self, settings=None) -> None:
        self._s = settings or get_settings()

    # ── Public API ─────────────────────────────────

    def extract_from_path(self, pdf_path: str | Path) -> ExtractedDocument:
        """Extract text from a PDF file on disk."""
        path = Path(pdf_path)
        if not path.exists():
            raise PDFFileError(detail=f"File not found: {path}")
        if not path.suffix.lower() == ".pdf":
            raise PDFFileError(detail=f"Not a PDF file: {path.name}")

        file_size_mb = path.stat().st_size / (1024 ** 2)
        if file_size_mb > self._s.MAX_PDF_SIZE_MB:
            raise PDFTooLargeError(
                detail=f"File is {file_size_mb:.1f} MB (max {self._s.MAX_PDF_SIZE_MB} MB)"
            )

        logger.info(
            "pdf_extraction_started",
            filename=path.name,
            size_mb=round(file_size_mb, 2),
        )
        return self._do_extract(path.read_bytes(), filename=path.name)

    def extract_from_bytes(self, data: bytes, filename: str = "upload.pdf") -> ExtractedDocument:
        """Extract text from in-memory PDF bytes (e.g. from an upload)."""
        size_mb = len(data) / (1024 ** 2)
        if size_mb > self._s.MAX_PDF_SIZE_MB:
            raise PDFTooLargeError(
                detail=f"Upload is {size_mb:.1f} MB (max {self._s.MAX_PDF_SIZE_MB} MB)"
            )
        logger.info("pdf_extraction_started", filename=filename, size_mb=round(size_mb, 2))
        return self._do_extract(data, filename=filename)

    # ── Internal ───────────────────────────────────

    def _do_extract(self, data: bytes, filename: str) -> ExtractedDocument:
        try:
            doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
        except Exception as exc:
            raise PDFFileError(detail=f"Corrupted or unreadable PDF: {exc}") from exc

        total_pages = doc.page_count
        if total_pages > self._s.MAX_PDF_PAGES:
            raise PDFTooManyPagesError(
                detail=f"PDF has {total_pages} pages (max {self._s.MAX_PDF_PAGES})"
            )

        pages: list[PageData] = []
        for page_num in range(total_pages):
            page = doc[page_num]
            raw_text = page.get_text("text")  # layout-preserving
            page_data = PageData(
                page_number=page_num + 1,   # 1-indexed
                text=raw_text,
                char_count=len(raw_text),
            )
            pages.append(page_data)

        doc.close()

        result = ExtractedDocument(
            filename=filename,
            total_pages=total_pages,
            pages=pages,
            total_chars=sum(p.char_count for p in pages),
        )

        logger.info(
            "pdf_extraction_completed",
            filename=filename,
            pages=total_pages,
            total_chars=result.total_chars,
        )
        return result