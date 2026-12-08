"""
Custom exception hierarchy for LEGALGPT.

Every service raises a specific exception; the global handler in
app/main.py converts them to structured JSON responses.
"""

from __future__ import annotations


class LegalGPTError(Exception):
    """Base exception for the application."""

    status_code: int = 500
    detail: str = "Internal server error."

    def __init__(self, detail: str | None = None, **kwargs: object) -> None:
        if detail:
            self.detail = detail
        super().__init__(self.detail)


# ── PDF / Ingestion ────────────────────────────────

class PDFExtractionError(LegalGPTError):
    status_code = 422
    detail = "Failed to extract text from PDF."


class PDFFileError(PDFExtractionError):
    status_code = 400
    detail = "Invalid or corrupted PDF file."


class PDFTooLargeError(PDFFileError):
    status_code = 413
    detail = "PDF exceeds the maximum allowed size."


class PDFTooManyPagesError(PDFFileError):
    status_code = 413
    detail = "PDF exceeds the maximum allowed number of pages."


# ── Text Processing ────────────────────────────────

class TextProcessingError(LegalGPTError):
    status_code = 422
    detail = "Failed to process text."


class ChunkingError(TextProcessingError):
    status_code = 500
    detail = "Failed to chunk document text."


# ── Embedding / Vector DB ─────────────────────────

class EmbeddingError(LegalGPTError):
    status_code = 503
    detail = "Embedding service unavailable."


class VectorDBError(LegalGPTError):
    status_code = 503
    detail = "Vector database error."


# ── LLM ────────────────────────────────────────────

class LLMError(LegalGPTError):
    status_code = 502
    detail = "LLM service error."


class LLMPromptError(LLMError):
    status_code = 422
    detail = "Invalid prompt or context provided."


# ── General ────────────────────────────────────────

class ConfigurationError(LegalGPTError):
    status_code = 500
    detail = "Application configuration error."