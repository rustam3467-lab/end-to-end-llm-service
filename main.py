import logging

from fastapi import FastAPI

from api.routes import router as api_router
from config.settings import settings

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="YandexGPT Text Processor",
    description="HTTP API for summarizing and extracting key points from text via YandexGPT.",
    version="0.3.0",
)

app.include_router(api_router, prefix="/api")
