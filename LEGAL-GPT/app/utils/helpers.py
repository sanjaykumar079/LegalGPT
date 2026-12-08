"""
Shared utility functions.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path


def file_hash(path: Path) -> str:
    """SHA-256 hash of a file (used for dedup)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def generate_chunk_id() -> str:
    return uuid.uuid4().hex


def validate_pdf_extension(filename: str) -> bool:
    return filename.lower().endswith(".pdf")


def is_legal_pdf_name(filename: str) -> bool:
    """Heuristic: reject clearly non-legal files."""
    skip = {".jpg", ".png", ".gif", ".mp4", ".zip", ".exe"}
    return not any(filename.lower().endswith(s) for s in skip)


# ── Sentence boundary helper (Day 3) ─────────────

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\u2019\u2018(])")


def find_sentence_boundary(text: str, start: int, end: int) -> int | None:
    """
    Given a window [start, end), find the last sentence-ending
    punctuation mark so we can break on a natural boundary.

    Returns the index just AFTER the punctuation, or None.
    """
    window = text[start:end]
    matches = list(_SENTENCE_END.finditer(window))
    if matches:
        last = matches[-1]
        return start + last.end()
    # fallback: last space
    last_space = window.rfind(" ")
    if last_space > 0:
        return start + last_space + 1
    return None