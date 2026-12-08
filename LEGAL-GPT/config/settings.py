"""
Central application configuration.

Every tunable is pulled from environment variables / .env file.
Use `get_settings()` anywhere instead of reading os.environ directly.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Single source of truth for all configuration.

    Priority: 1) environment variables  2) .env file  3) defaults below.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ─────────────────────────────────
    APP_NAME: str = "LEGALGPT"
    APP_ENV: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = True
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # ── Paths ───────────────────────────────────────
    DATA_DIR: Path = Path("./data")
    UPLOAD_DIR: Path = Path("./data/uploads")
    PROCESSED_DIR: Path = Path("./data/processed")
    VECTOR_DB_DIR: Path = Path("./data/vector_db")

    # ── PDF / Text ──────────────────────────────────
    CHUNK_SIZE_CHARS: int = 1500
    CHUNK_OVERLAP_CHARS: int = 200
    MAX_PDF_PAGES: int = 500
    MAX_PDF_SIZE_MB: int = 50

    # ── Embeddings ──────────────────────────────────
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DEVICE: str = "cpu"

    # ── Vector DB ───────────────────────────────────
    CHROMA_COLLECTION: str = "legal_gpt_docs"
    CHROMA_PERSIST_DIR: str = "./data/vector_db"

    # ── LLM ─────────────────────────────────────────
    LLM_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "llama3"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 2048
    LLM_TIMEOUT_SECONDS: int = 120

    # ── OpenAI (optional fallback) ─────────────────
    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL: str = "gpt-4o-mini"

    # ── Security ────────────────────────────────────
    API_SECRET_KEY: str = "change-me"
    CORS_ORIGINS: list[str] = ["http://localhost:3000"]

    # ── Logging ─────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "structlog"

    # ── Validators ──────────────────────────────────
    @field_validator("UPLOAD_DIR", "PROCESSED_DIR", "VECTOR_DB_DIR", mode="after")
    @classmethod
    def ensure_dirs(cls, v: Path) -> Path:
        v.mkdir(parents=True, exist_ok=True)
        return v


@lru_cache()
def get_settings() -> Settings:
    """Cached singleton — call from anywhere."""
    return Settings()