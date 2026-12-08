"""
Legal Text Cleaning Service

Normalises raw PDF-extracted text for downstream chunking
and embedding.

Handles:
  • Collapsed / expanded whitespace
  • Hyphenated line breaks  ("non-\ncompliance" → "noncompliance")
  • Legal section symbols (§, ¶, etc.)
  • Control characters that break embeddings
  • Repeated whitespace from multi-column PDFs
"""

from __future__ import annotations

import re

from app.core.logging_config import get_logger

logger = get_logger(__name__)

# ── Pre-compiled patterns ──────────────────────────

# Multiple whitespace (incl. \n, \t, \r) → single space
_WS = re.compile(r"\s+")

# Hyphen at end of line followed by newline + next word
# "non-\ncompliance" → "noncompliance"
# "con-\nstitutional" → "constitutional"
_HYPHEN_BREAK = re.compile(r"(\w+)-\s*\n\s*(\w+)")

# Hyphenated legal terms that should NOT be joined
# Keep a small allowlist of common legal hyphens
_LEGAL_HYPHEN = re.compile(
    r"\b(non-|co-|multi-|quasi-|ex-|pre-|post-|re-|sub-|super-"
    r"anti-|inter-|intra-|extra-|bi-|tri-|mono-|poly-)"
    r"(compliance|contract|party|claim|agreement|liability|interest|"
    r"party|tort|statute|regulation|judgment|verdict|precedent)\b",
    re.IGNORECASE,
)

# Remove control chars (keep \n for page markers, \t for tables)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Repeated periods / punctuation (OCR artifacts)
_REPUNCT = re.compile(r"([.!?])\1{2,}")


class TextCleaningService:
    """
    Stateless. Call .clean() on raw page text.
    """

    def clean(self, text: str) -> str:
        """
        Clean a block of raw legal text.

        Returns a normalised string with:
        - single spaces
        - fixed hyphenated line breaks
        - no control characters
        - preserved section / paragraph symbols
        """
        if not text or not text.strip():
            return ""

        original_len = len(text)

        # 1. Remove control characters
        text = _CONTROL.sub("", text)

        # 2. Fix hyphenated line breaks
        #    First protect legal hyphens, then join the rest
        protected: list[str] = []
        for i, m in enumerate(_LEGAL_HYPHEN.finditer(text)):
            placeholder = f"\x00LH{i}\x00"
            text = text.replace(m.group(0), placeholder)
            protected.append(m.group(0))

        text = _HYPHEN_BREAK.sub(r"\1\2", text)

        # Restore protected legal hyphens
        for i, original in enumerate(protected):
            text = text.replace(f"\x00LH{i}\x00", original)

        # 3. Collapse whitespace
        text = _WS.sub(" ", text)

        # 4. Remove repeated punctuation
        text = _REPUNCT.sub(r"\1", text)

        # 5. Strip leading / trailing whitespace
        text = text.strip()

        cleaned_len = len(text)
        if original_len > 0:
            logger.debug(
                "text_cleaned",
                before_chars=original_len,
                after_chars=cleaned_len,
                reduction_pct=round(100 * (1 - cleaned_len / original_len), 2),
            )

        return text

    def clean_pages(self, pages: list[dict[str, object]]) -> list[dict[str, object]]:
        """
        Clean text for every page. Preserves the dict structure
        so callers can iterate with the same keys.
        """
        cleaned: list[dict[str, object]] = []
        for page in pages:
            page_copy = dict(page)
            raw = str(page_copy.get("text", ""))
            page_copy["text"] = self.clean(raw)
            page_copy["char_count"] = len(page_copy["text"])  # type: ignore
            cleaned.append(page_copy)
        return cleaned