"""
FastAPI application entry point.

Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.core.exceptions import LegalGPTError
from app.core.logging_config import configure_logging, get_logger
from config.settings import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks."""
    logger = get_logger("startup")
    settings = get_settings()

    logger.info(
        "app_starting",
        name=settings.APP_NAME,
        env=settings.APP_ENV,
        debug=settings.DEBUG,
    )

    # Pre-warm embedding model in background (non-blocking)
    # (Optional: uncomment to load at startup)
    # from app.api.dependencies import get_embedding_service
    # import asyncio
    # asyncio.create_task(asyncio.to_thread(get_embedding_service()._load_model))

    yield

    logger.info("app_stopped")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        version="0.1.0",
        description="RAG chatbot for legal documents",
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    # ── CORS ───────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ────────────────────────────────────
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(documents_router)

    # ── Global exception handler ───────────────────
    @app.exception_handler(LegalGPTError)
    async def legalgpt_error_handler(
        request: Request, exc: LegalGPTError
    ) -> JSONResponse:
        logger = get_logger("errors")
        logger.error(
            "request_error",
            path=request.url.path,
            method=request.method,
            error_type=type(exc).__name__,
            detail=exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": type(exc).__name__, "detail": exc.detail},
        )

    # Catch-all for unhandled exceptions
    @app.exception_handler(Exception)
    async def unhandled_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger = get_logger("errors")
        logger.exception("unhandled_exception", path=request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "InternalServerError", "detail": "An unexpected error occurred."},
        )

    return app


# Module-level `app` for `uvicorn app.main:app`
app = create_app()