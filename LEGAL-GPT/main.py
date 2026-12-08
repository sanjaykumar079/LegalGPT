"""
Entry point:  python main.py
"""

from __future__ import annotations

import uvicorn

from app.core.logging_config import configure_logging, get_logger
from config.settings import get_settings

logger = get_logger("main")


def main() -> None:
    configure_logging()
    settings = get_settings()

    logger.info(
        "starting_server",
        host=settings.API_HOST,
        port=settings.API_PORT,
        env=settings.APP_ENV,
    )

    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.APP_ENV == "development",
        log_level=settings.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()