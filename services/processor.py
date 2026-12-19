import hashlib
import logging

from llm.client import LLMServiceError
from llm.client import process_text as _call_llm
from services.cache import InMemoryCache

logger = logging.getLogger(__name__)

# Module-level cache instance
_cache = InMemoryCache()

FALLBACK_MESSAGE = (
    "Сервис генерации временно недоступен. "
    "Попробуйте повторить запрос позже."
)


def _text_hash(text: str) -> str:
    """Return first 12 chars of SHA-256 hash (safe for logging)."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def process_text(text: str, mode: str) -> dict:
    """Process user text: check cache, call LLM, post-process, cache result.

    Args:
        text: Raw user text.
        mode: Processing mode — 'summary' or 'key_points'.

    Returns:
        dict with keys: status, result, cached.
    """
    logger.info(
        "process_text: hash=%s mode=%s text_len=%d",
        _text_hash(text),
        mode,
        len(text),
    )

    # ── 1. Cache lookup ──────────────────────────────────────────────
    cached = _cache.get(text, mode)
    if cached is not None:
        logger.info(
            "cache hit — returning stored result: hash=%s mode=%s",
            _text_hash(text),
            mode,
        )
        return {"status": "ok", "result": cached, "cached": True}

    logger.info(
        "cache miss — calling LLM: hash=%s mode=%s",
        _text_hash(text),
        mode,
    )

    # ── 2. LLM call ──────────────────────────────────────────────────
    try:
        raw_result = _call_llm(text, mode=mode)
    except LLMServiceError as exc:
        logger.error(
            "LLMServiceError: hash=%s mode=%s error=%s",
            _text_hash(text),
            mode,
            exc,
        )
        return {"status": "fallback", "result": FALLBACK_MESSAGE, "cached": False}
    except Exception:  # noqa: BLE001
        logger.error(
            "Unexpected error during LLM call: hash=%s mode=%s",
            _text_hash(text),
            mode,
        )
        return {"status": "fallback", "result": FALLBACK_MESSAGE, "cached": False}

    # ── 3. Post-processing ───────────────────────────────────────────
    if not raw_result or not raw_result.strip():
        logger.warning(
            "LLM returned empty response: hash=%s mode=%s",
            _text_hash(text),
            mode,
        )
        return {"status": "fallback", "result": FALLBACK_MESSAGE, "cached": False}

    cleaned = raw_result.strip()

    # ── 4. Store in cache ────────────────────────────────────────────
    _cache.set(text, mode, cleaned)
    logger.info(
        "result cached and returned: hash=%s mode=%s len=%d",
        _text_hash(text),
        mode,
        len(cleaned),
    )

    return {"status": "ok", "result": cleaned, "cached": False}
