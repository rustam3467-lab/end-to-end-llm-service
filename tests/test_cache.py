import time

from services.cache import InMemoryCache


class TestInMemoryCache:
    """Tests for services.cache.InMemoryCache."""

    def test_cache_miss(self):
        cache = InMemoryCache(ttl=60)
        assert cache.get("text", "mode") is None

    def test_cache_set_and_get(self):
        cache = InMemoryCache(ttl=60)
        cache.set("text", "mode", "result")
        assert cache.get("text", "mode") == "result"

    def test_different_keys(self):
        cache = InMemoryCache(ttl=60)
        cache.set("text_a", "mode", "result_a")
        cache.set("text_b", "mode", "result_b")
        assert cache.get("text_a", "mode") == "result_a"
        assert cache.get("text_b", "mode") == "result_b"

    def test_cache_expired(self):
        cache = InMemoryCache(ttl=1)
        cache.set("text", "mode", "result")
        time.sleep(1.1)
        assert cache.get("text", "mode") is None

    def test_cache_overwrite(self):
        cache = InMemoryCache(ttl=60)
        cache.set("text", "mode", "old")
        cache.set("text", "mode", "new")
        assert cache.get("text", "mode") == "new"
