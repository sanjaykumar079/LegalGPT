"""
Domain model representing a legal document after PDF extraction.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PageData(BaseModel):
    """A single page of extracted text."""

    page_number: int = Field(..., ge=1, description="1-indexed page number")
    text: str = Field(..., description="Raw extracted text")
    char_count: int = Field(0, ge=0, description="Character count of text")


class ExtractedDocument(BaseModel):
    """Result of PDF text extraction for one document."""

    filename: str
    total_pages: int
    pages: list[PageData]
    total_chars: int = Field(0, ge=0)

    def full_text(self) -> str:
        """Concatenated text of all pages with page markers."""
        parts: list[str] = []
        for p in self.pages:
            parts.append(f"[PAGE {p.page_number}] {p.text}")
        return "\n\n".join(parts)