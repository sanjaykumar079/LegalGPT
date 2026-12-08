"""
Domain model for a text chunk ready for embedding.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field


class LegalChunk(BaseModel):
    """
    A single chunk of legal text.

    Each chunk carries provenance metadata so the RAG pipeline
    can cite the exact document, page, and character range.
    """

    chunk_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        description="Unique identifier",
    )
    document_name: str = Field(..., description="Source PDF filename")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    text: str = Field(..., min_length=1, description="Chunk text")
    start_char: int = Field(0, ge=0)
    end_char: int = Field(0, ge=0)
    char_count: int = Field(0, ge=0)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    # Provenance metadata stored alongside the embedding
    def metadata(self) -> dict[str, str]:
        return {
            "document": self.document_name,
            "page": str(self.page_number),
            "start_char": str(self.start_char),
            "end_char": str(self.end_char),
        }