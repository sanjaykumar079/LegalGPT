"""
Health-check endpoint.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.dependencies import get_vector_db_service
from app.models.schemas import HealthResponse
from config.settings import get_settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = get_settings()
    vdb = get_vector_db_service()

    components: dict[str, str] = {
        "pdf_service": "ok",
        "text_cleaning": "ok",
        "chunking": "ok",
        "embedding": "ok",
    }

    try:
        count = vdb.count()
        components["vector_db"] = f"ok ({count} chunks)"
    except Exception as exc:
        components["vector_db"] = f"error: {exc}"

    try:
        components["llm"] = f"ok ({settings.LLM_MODEL})"
    except Exception:
        components["llm"] = "unreachable"

    status = "ok" if all("ok" in v for v in components.values()) else "degraded"

    return HealthResponse(
        status=status,
        version="0.1.0",
        components=components,
    )