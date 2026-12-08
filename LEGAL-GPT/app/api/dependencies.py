"""
Dependency injection container.

FastAPI calls these functions and injects the results
into route handlers.
"""

from __future__ import annotations

from functools import lru_cache

from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.pdf_service import PDFService
from app.services.text_cleaning_service import TextCleaningService
from app.services.vector_db_service import VectorDBService
from config.settings import get_settings


@lru_cache()
def get_pdf_service() -> PDFService:
    return PDFService(settings=get_settings())


@lru_cache()
def get_text_cleaning_service() -> TextCleaningService:
    return TextCleaningService()


@lru_cache()
def get_chunking_service() -> ChunkingService:
    return ChunkingService(settings=get_settings())


@lru_cache()
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService(settings=get_settings())


@lru_cache()
def get_vector_db_service() -> VectorDBService:
    return VectorDBService(settings=get_settings())


@lru_cache()
def get_llm_service() -> LLMService:
    return LLMService(settings=get_settings())