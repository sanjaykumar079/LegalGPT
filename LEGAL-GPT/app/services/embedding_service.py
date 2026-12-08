"""
Embedding Service

Wraps sentence-transformers to turn text chunks into dense vectors.
Lazily loads the model on first use (memory-efficient for
short-lived containers).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from app.core.exceptions import EmbeddingError
from app.core.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)


class EmbeddingService:
    """
    Thread-safe (GIL + single model instance).
    Call .embed() with a list of strings; returns a list of
    numpy arrays (each shape = (384,) for MiniLM-L6-v2).
    """

    def __init__(self, settings=None) -> None:
        self._s = settings or get_settings()
        self._model = None
        self._dim: int | None = None

    # ── Lazy model loading ─────────────────────────

    def _load_model(self) -> None:
        if self._model is not None:
            return
        logger.info("loading_embedding_model", model=self._s.EMBEDDING_MODEL)
        t0 = time.perf_counter()
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self._s.EMBEDDING_MODEL,
                device=self._s.EMBEDDING_DEVICE,
            )
            self._dim = self._model.get_sentence_embedding_dimension()
        except Exception as exc:
            raise EmbeddingError(
                detail=f"Failed to load model '{self._s.EMBEDDING_MODEL}': {exc}"
            ) from exc
        logger.info(
            "embedding_model_loaded",
            model=self._s.EMBEDDING_MODEL,
            dim=self._dim,
            load_time_s=round(time.perf_counter() - t0, 2),
        )

    # ── Public API ─────────────────────────────────

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of texts.

        Returns list of float vectors, one per input text.
        """
        if not texts:
            return []

        self._load_model()
        assert self._model is not None

        logger.info("embedding_batch", count=len(texts))
        t0 = time.perf_counter()

        # Encode with batch_size to avoid OOM
        vectors = self._model.encode(
            texts,
            batch_size=self._s.EMBEDDING_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,  # unit vectors → cosine == dot
        )

        elapsed = time.perf_counter() - t0
        logger.info(
            "embedding_batch_done",
            count=len(texts),
            elapsed_s=round(elapsed, 3),
            dim=self._dim,
        )

        return [v.tolist() for v in vectors]

    def embed_single(self, text: str) -> list[float]:
        """Convenience for a single text."""
        result = self.embed([text])
        return result[0]

    @property
    def dimension(self) -> int:
        self._load_model()
        assert self._dim is not None
        return self._dim