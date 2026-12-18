import logging

from fastapi import FastAPI

from config.settings import settings

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="YandexGPT Text Processor",
    description="HTTP API for summarizing and extracting key points from text via YandexGPT.",
    version="0.2.0",
)

# Mount application routers
from api.routes import router as api_router

app.include_router(api_router, prefix="/api")
