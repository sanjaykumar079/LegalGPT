"""
Structured logging configuration using structlog + stdlib logging.

In development  → pretty coloured JSON
In production   → machine-readable JSON to stdout
"""

from __future__ import annotations

import logging
import sys

import structlog

from config.settings import get_settings


def configure_logging() -> None:
    """Call once at application startup."""
    settings = get_settings()
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    # ── structlog processors ───────────────────────
    shared_processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.APP_ENV == "production":
        shared_processors.append(
            structlog.processors.JSONRenderer()
        )
    else:
        shared_processors.append(
            structlog.dev.ConsoleRenderer()
        )

    # ── Configure stdlib logging ───────────────────
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    # Silence noisy third-party loggers
    for noisy in ("chromadb", "sentence_transformers", "fitz"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # ── Configure structlog ────────────────────────
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.UnicodeDecoder(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # ── Attach formatter to root logger ────────────
    handler = logging.StreamHandler(sys.stdout)
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=shared_processors + [
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
        ],
        foreign_pre_chain=shared_processors,
    )
    handler.setFormatter(formatter)
    logging.getLogger().handlers.clear()
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(level)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Convenience: import and call this in every module.

    Usage:
        logger = get_logger(__name__)
        logger.info("document_ingested", doc_id="abc123", pages=42)
    """
    return structlog.get_logger(name)