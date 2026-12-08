"""
LLM Service

Talks to a local Ollama instance (primary) or OpenAI API (fallback).
Uses httpx for async HTTP calls.
"""

from __future__ import annotations

import httpx

from app.core.exceptions import LLMError, LLMPromptError
from app.core.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)

# ── System prompt for legal RAG ───────────────────

_SYSTEM_PROMPT = """\
You are LEGALGPT, a legal document analysis assistant.

Rules:
1. Answer ONLY based on the provided context (retrieved legal text).
2. Cite the document name and page number for every factual claim.
3. If the context does not contain the answer, say:
   "I could not find relevant information in the provided documents."
4. Do NOT fabricate legal citations or case law.
5. Use plain, precise legal language. Avoid speculation.
6. If the user asks for legal advice, include the disclaimer:
   "This is AI-generated analysis, not legal advice. Consult a licensed attorney."
"""


class LLMService:
    """
    Stateless (httpx client is created per request to avoid
    connection-pool issues in async contexts).
    """

    def __init__(self, settings=None) -> None:
        self._s = settings or get_settings()

    async def generate(
        self,
        question: str,
        context_chunks: list[str],
    ) -> str:
        """
        Send a RAG prompt to the LLM and return the answer.

        Args:
            question:       user's natural-language question
            context_chunks: list of retrieved chunk texts
        """
        if not context_chunks:
            raise LLMPromptError(detail="No context provided for the LLM.")

        context_block = "\n\n---\n\n".join(
            f"[Chunk {i+1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
        )

        prompt = (
            f"CONTEXT:\n{context_block}\n\n"
            f"QUESTION: {question}\n\n"
            "ANSWER:"
        )

        # Try Ollama first
        try:
            return await self._call_ollama(prompt)
        except Exception as ollama_exc:
            logger.warning(
                "ollama_unavailable",
                error=str(ollama_exc),
                fallback="openai" if self._s.OPENAI_API_KEY else "none",
            )
            if self._s.OPENAI_API_KEY:
                return await self._call_openai(prompt)
            raise LLMError(
                detail=f"Ollama unavailable and no OpenAI fallback: {ollama_exc}"
            ) from ollama_exc

    # ── Ollama ────────────────────────────────────

    async def _call_ollama(self, prompt: str) -> str:
        url = f"{self._s.LLM_BASE_URL}/api/generate"
        payload = {
            "model": self._s.LLM_MODEL,
            "prompt": prompt,
            "system": _SYSTEM_PROMPT,
            "stream": False,
            "options": {
                "temperature": self._s.LLM_TEMPERATURE,
                "num_predict": self._s.LLM_MAX_TOKENS,
            },
        }
        async with httpx.AsyncClient(timeout=self._s.LLM_TIMEOUT_SECONDS) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()

    # ── OpenAI fallback ───────────────────────────

    async def _call_openai(self, prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self._s.OPENAI_API_KEY}"}
        payload = {
            "model": self._s.OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self._s.LLM_TEMPERATURE,
            "max_tokens": self._s.LLM_MAX_TOKENS,
        }
        async with httpx.AsyncClient(timeout=self._s.LLM_TIMEOUT_SECONDS) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()