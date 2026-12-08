"""
Vector DB Service (ChromaDB)

Persists embeddings + metadata to disk so the RAG pipeline
survives process restarts.

Collection layout:
  id          → chunk_id (hex)
  embedding   → float vector
  document    → raw text chunk
  metadata    → {document, page, start_char, end_char}
"""

from __future__ import annotations

from app.core.exceptions import VectorDBError
from app.core.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)


class VectorDBService:
    """
    Wraps ChromaDB PersistentClient.

    Usage:
        vdb = VectorDBService()
        vdb.upsert_chunks(chunks, embeddings)
        hits = vdb.query("What is the termination clause?", top_k=5)
    """

    def __init__(self, settings=None) -> None:
        self._s = settings or get_settings()
        self._client = None
        self._collection = None

    # ── Lazy init ─────────────────────────────────

    def _ensure_collection(self):
        if self._collection is not None:
            return
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=self._s.CHROMA_PERSIST_DIR,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self._s.CHROMA_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "vector_db_ready",
                collection=self._s.CHROMA_COLLECTION,
                count=self._collection.count(),
            )
        except Exception as exc:
            raise VectorDBError(
                detail=f"Failed to initialise ChromaDB: {exc}"
            ) from exc

    # ── Write ─────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: list,          # list[LegalChunk]
        embeddings: list[list[float]],
    ) -> None:
        """
        Upsert chunks into the collection.
        `chunks` and `embeddings` must be the same length and order.
        """
        if len(chunks) != len(embeddings):
            raise VectorDBError(
                detail=f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})"
            )
        if not chunks:
            return

        self._ensure_collection()
        assert self._collection is not None

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata() for c in chunks]

        # ChromaDB has a batch limit; chunk the upsert
        BATCH = 512
        for i in range(0, len(ids), BATCH):
            self._collection.upsert(
                ids=ids[i : i + BATCH],
                embeddings=embeddings[i : i + BATCH],
                documents=documents[i : i + BATCH],
                metadatas=metadatas[i : i + BATCH],
            )

        logger.info("chunks_upserted", count=len(chunks))

    def delete_by_document(self, document_name: str) -> None:
        """Remove all chunks belonging to a specific document."""
        self._ensure_collection()
        assert self._collection is not None
        self._collection.delete(where={"document": document_name})
        logger.info("chunks_deleted", document=document_name)

    # ── Read ──────────────────────────────────────

    def query(
        self,
        embedding: list[float],
        top_k: int = 5,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Cosine-similarity search.

        Returns list of dicts:
          {
            "id": "chunk_id",
            "document": "text",
            "metadata": {"document": "...", "page": "7", ...},
            "distance": 0.82,          # Chroma cosine distance (0=identical)
            "relevance_score": 0.18,   # 1 - distance
          }
        """
        self._ensure_collection()
        assert self._collection is not None

        try:
            result = self._collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                where=where,
            )
        except Exception as exc:
            raise VectorDBError(detail=f"Query failed: {exc}") from exc

        hits: list[dict] = []
        if result and result.get("ids") and result["ids"][0]:
            for i, hit_id in enumerate(result["ids"][0]):
                dist = result.get("distances", [[0] * len(result["ids"][0])])[0][i]
                hits.append(
                    {
                        "id": hit_id,
                        "document": (result.get("documents") or [[None] * len(result["ids"][0])])[0][i],
                        "metadata": (result.get("metadatas") or [[None] * len(result["ids"][0])])[0][i],
                        "distance": dist,
                        "relevance_score": round(1.0 - dist, 4),
                    }
                )
        return hits

    def count(self) -> int:
        self._ensure_collection()
        assert self._collection is not None
        return self._collection.count()