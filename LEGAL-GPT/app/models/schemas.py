"""
API request / response schemas (Pydantic) for the REST endpoints.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────

class IngestResponse(BaseModel):
    document_name: str
    total_pages: int
    total_chunks: int
    chunks_per_page: dict[int, int] = {}
    ingested_at: datetime


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    document_filter: str | None = Field(None, description="Optional filename filter")


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    tokens_used: int = 0


class SourceCitation(BaseModel):
    document: str
    page: int
    text_snippet: str
    relevance_score: float


# ── Health ────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    components: dict[str, str]