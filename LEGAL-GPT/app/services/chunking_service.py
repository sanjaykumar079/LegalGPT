"""
Legal-Aware Chunking Service (Day 3)

Splits cleaned text into fixed-size chunks with:
  • Overlap to preserve context across boundaries
  • Sentence / paragraph boundary detection
  • Per-page provenance metadata
  • Legal section heading awareness ("SECTION 4.2 — Definitions")

Why overlap?
  A legal clause may span two paragraphs. Without overlap the
  second chunk starts mid-sentence and the embedding misses
  the subject noun from the first chunk.

Why section-aware?
  "ARTICLE 3" / "SECTION 4.2" / "CLAUSE 7" are natural
  semantic boundaries in legal documents. We try to break
  on these first, then fall back to sentences.
"""

from __future__ import annotations

import re
import uuid

from app.core.logging_config import get_logger
from app.core.exceptions import ChunkingError
from app.models.chunk import LegalChunk
from app.utils.helpers import find_sentence_boundary
from config.settings import get_settings

logger = get_logger(__name__)

# ── Legal section boundary pattern ─────────────────
# Matches lines like:
#   "SECTION 4.2 - Definitions"
#   "ARTICLE III"
#   "CLAUSE 7(a)"
#   "¶ 12"
#   "§ 501"
_SECTION = re.compile(
    r"^\s*("
    r"(?:SECTION|Section|ARTICLE|Article|CLAUSE|Clause|PROVISION|Provision)"
    r"\s+\d+(?:\.\d+)*"
    r"|(?:§|¶)\s*\d+"
    r")"
    r"[^\n]*$",
    re.MULTILINE,
)


class ChunkingService:
    """
    Stateless. Instantiate once.

    Usage:
        svc = ChunkingService()
        chunks = svc.chunk_pages(pages, document_name="contract.pdf")
    """

    def __init__(self, settings=None) -> None:
        self._s = settings or get_settings()
        self._chunk_size = self._s.CHUNK_SIZE_CHARS
        self._overlap = self._s.CHUNK_OVERLAP_CHARS

    # ── Public API ─────────────────────────────────

    def chunk_pages(
        self,
        pages: list[dict[str, object]],
        document_name: str,
    ) -> list[LegalChunk]:
        """
        Chunk a list of page dicts (each with 'page_number' and 'text').

        Returns a flat list of LegalChunk objects, each tagged
        with its source page.
        """
        if not pages:
            raise ChunkingError(detail="No pages provided for chunking.")

        all_chunks: list[LegalChunk] = []

        for page in pages:
            page_num = int(page.get("page_number", 0))  # type: ignore[arg-type]
            text = str(page.get("text", ""))
            if not text.strip():
                continue

            page_chunks = self._chunk_single_page(text, page_num, document_name)
            all_chunks.extend(page_chunks)

        logger.info(
            "chunking_completed",
            document=document_name,
            total_chunks=len(all_chunks),
            pages_processed=len(pages),
            avg_chunk_size=round(
                sum(c.char_count for c in all_chunks) / max(len(all_chunks), 1), 1
            ),
        )
        return all_chunks

    # ── Internal ───────────────────────────────────

    def _chunk_single_page(
        self,
        text: str,
        page_num: int,
        document_name: str,
    ) -> list[LegalChunk]:
        """Chunk one page's text, preferring section boundaries."""
        chunks: list[LegalChunk] = []
        start = 0
        total = len(text)

        while start < total:
            end = min(start + self._chunk_size, total)

            # 1) Try to break at a legal section heading
            section_break = self._find_section_break(text, start, end)
            if section_break and section_break - start > self._chunk_size // 2:
                end = section_break

            # 2) Otherwise break at sentence boundary
            else:
                sentence_break = find_sentence_boundary(text, start, end)
                if sentence_break and sentence_break - start > 100:
                    end = sentence_break

            chunk_text = text[start:end].strip()
            if not chunk_text:
                start = end
                continue

            chunk = LegalChunk(
                chunk_id=uuid.uuid4().hex,
                document_name=document_name,
                page_number=page_num,
                text=chunk_text,
                start_char=start,
                end_char=end,
                char_count=len(chunk_text),
            )
            chunks.append(chunk)

            # Advance with overlap
            start = max(start + 1, end - self._overlap)

        return chunks

    @staticmethod
    def _find_section_break(text: str, start: int, end: int) -> int | None:
        """
        Look for a legal section heading within [start, end).
        Return the index where the heading line begins, or None.
        """
        window = text[start:end]
        matches = list(_SECTION.finditer(window))
        # Take the first match that is at least 1/3 into the window
        for m in matches:
            if m.start() > len(window) // 3:
                return start + m.start()
        return None