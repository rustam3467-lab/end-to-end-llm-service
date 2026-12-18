import logging
import time

from config.settings import settings

logger = logging.getLogger(__name__)


class CacheEntry:
    """A single cache entry with a TTL."""

    __slots__ = ("expires_at", "value")

    def __init__(self, value: str, ttl: int) -> None:
        self.value = value
        self.expires_at = time.monotonic() + ttl

    @property
    def is_expired(self) -> bool:
        return time.monotonic() > self.expires_at


class InMemoryCache:
    """Simple in-memory cache with TTL-based eviction.

    Cache key is a tuple of (text, mode).
    """

    def __init__(self, ttl: int | None = None) -> None:
        self._store: dict[str, CacheEntry] = {}
        self._ttl = ttl or settings.CACHE_TTL

    def _make_key(self, text: str, mode: str) -> str:
        return f"{text}:{mode}"

    def get(self, text: str, mode: str) -> str | None:
        """Return cached value or None (cache miss)."""
        key = self._make_key(text, mode)
        entry = self._store.get(key)

        if entry is None:
            logger.info("cache miss: key=%s", key)
            return None

        if entry.is_expired:
            del self._store[key]
            logger.info("cache miss (expired): key=%s", key)
            return None

        logger.info("cache hit: key=%s", key)
        return entry.value

    def set(self, text: str, mode: str, value: str) -> None:
        """Store a value in the cache."""
        key = self._make_key(text, mode)
        self._store[key] = CacheEntry(value, self._ttl)
        logger.info("cache set: key=%s", key)
