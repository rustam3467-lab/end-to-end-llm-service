import hashlib
import logging
import threading
import time
from collections import OrderedDict

from config.settings import settings

logger = logging.getLogger(__name__)


def _text_hash(text: str) -> str:
    """Return first 12 chars of SHA-256 hash of text (safe for logging)."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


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
    """Thread-safe in-memory cache with TTL-based eviction and max size.

    Cache key is a tuple of (text, mode).
    """

    def __init__(
        self,
        ttl: int | None = None,
        max_size: int = 1000,
    ) -> None:
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._ttl = ttl or settings.CACHE_TTL
        self._max_size = max_size
        self._lock = threading.Lock()

    def _make_key(self, text: str, mode: str) -> str:
        return f"{text}:{mode}"

    def get(self, text: str, mode: str) -> str | None:
        """Return cached value or None (cache miss)."""
        key = self._make_key(text, mode)

        with self._lock:
            entry = self._store.get(key)

            if entry is None:
                logger.info(
                    "cache miss: hash=%s mode=%s text_len=%d",
                    _text_hash(text),
                    mode,
                    len(text),
                )
                return None

            if entry.is_expired:
                del self._store[key]
                logger.info(
                    "cache miss (expired): hash=%s mode=%s text_len=%d",
                    _text_hash(text),
                    mode,
                    len(text),
                )
                return None

            logger.info(
                "cache hit: hash=%s mode=%s text_len=%d",
                _text_hash(text),
                mode,
                len(text),
            )
            return entry.value

    def set(self, text: str, mode: str, value: str) -> None:
        """Store a value in the cache, evicting if over max_size."""
        key = self._make_key(text, mode)

        with self._lock:
            # Evict expired entries first
            self._evict_expired()

            # If still at capacity, evict oldest
            while len(self._store) >= self._max_size:
                self._store.popitem(last=False)  # evict oldest

            self._store[key] = CacheEntry(value, self._ttl)
            logger.info(
                "cache set: hash=%s mode=%s text_len=%d",
                _text_hash(text),
                mode,
                len(text),
            )

    def _evict_expired(self) -> None:
        """Remove all expired entries. Must be called under lock."""
        expired_keys = [
            k for k, v in self._store.items() if v.is_expired
        ]
        for k in expired_keys:
            del self._store[k]
