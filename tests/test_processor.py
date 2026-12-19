from unittest.mock import patch

from llm.client import LLMServiceError
from services.processor import _cache, process_text


class TestProcessText:
    """Tests for services.processor.process_text (business logic)."""

    def setup_method(self):
        """Очищаем кэш перед каждым тестом."""
        _cache._store.clear()

    # ── Cache hit ──────────────────────────────────────────────────────

    @patch("services.processor._call_llm", return_value="cached result")
    def test_cache_hit_returns_cached(self, mock_llm):
        """First call caches, second call returns cached=True."""
        # First call — cache miss, LLM is called
        result1 = process_text("cached text", "summary")
        assert result1["status"] == "ok"
        assert result1["cached"] is False

        # Second call — cache hit, LLM is NOT called again
        result2 = process_text("cached text", "summary")
        assert result2["status"] == "ok"
        assert result2["cached"] is True
        assert result2["result"] == "cached result"

        # LLM was called exactly once
        mock_llm.assert_called_once()

    @patch("services.processor._call_llm", side_effect=["summary result", "key_points result"])
    def test_cache_hit_different_mode(self, mock_llm):
        """Different mode should not return stale cache — triggers new LLM call."""
        # First call — summary
        result1 = process_text("cached text", "summary")
        assert result1["status"] == "ok"
        assert result1["cached"] is False
        assert result1["result"] == "summary result"

        # Second call — different mode, cache miss, new LLM call
        result2 = process_text("cached text", "key_points")
        assert result2["status"] == "ok"
        assert result2["cached"] is False
        assert result2["result"] == "key_points result"

        # LLM called twice — once per mode
        assert mock_llm.call_count == 2

    # ── Cache miss → LLM success ───────────────────────────────────────

    @patch("services.processor._call_llm", return_value="LLM produced summary")
    def test_cache_miss_llm_success(self, mock_llm):
        """Cache miss triggers LLM call; result is cached and returned."""
        result = process_text("fresh text", "summary")
        assert result["status"] == "ok"
        assert result["cached"] is False
        assert result["result"] == "LLM produced summary"
        mock_llm.assert_called_once_with("fresh text", mode="summary")

    @patch("services.processor._call_llm", return_value="  \n  points  \n  ")
    def test_post_processing_strips_whitespace(self, mock_llm):
        """Extra whitespace at edges is stripped."""
        result = process_text("whitespace text", "key_points")
        assert result["result"] == "  \n  points  \n  ".strip()

    @patch("services.processor._call_llm", return_value="")
    def test_empty_llm_response_fallback(self, mock_llm):
        """Empty LLM response triggers fallback."""
        result = process_text("empty text", "summary")
        assert result["status"] == "fallback"
        assert "Сервис генерации" in result["result"]

    @patch("services.processor._call_llm", return_value="   ")
    def test_whitespace_only_llm_response_fallback(self, mock_llm):
        """Whitespace-only LLM response triggers fallback."""
        result = process_text("whitespace text", "summary")
        assert result["status"] == "fallback"

    # ── Cache miss → LLM error (LLMServiceError) ───────────────────────

    @patch("services.processor._call_llm", side_effect=LLMServiceError("network down"))
    def test_llm_error_returns_fallback(self, mock_llm):
        """LLMServiceError is caught; fallback is returned."""
        result = process_text("error text", "summary")
        assert result["status"] == "fallback"
        assert "Сервис генерации" in result["result"]

    @patch("services.processor._call_llm", side_effect=LLMServiceError("timeout"))
    def test_llm_timeout_returns_fallback(self, mock_llm):
        """Timeout LLMServiceError is caught; fallback is returned."""
        result = process_text("timeout text", "summary")
        assert result["status"] == "fallback"

    # ── Cache miss → unexpected exception ──────────────────────────────

    @patch("services.processor._call_llm", side_effect=RuntimeError("unexpected crash"))
    def test_unexpected_exception_returns_fallback(self, mock_llm):
        """Any unexpected exception is caught; fallback is returned."""
        result = process_text("crash text", "summary")
        assert result["status"] == "fallback"
        assert "Сервис генерации" in result["result"]

    # ── Cache miss → invalid content type ──────────────────────────────

    @patch(
        "services.processor._call_llm",
        side_effect=LLMServiceError("Invalid content type from LLM"),
    )
    def test_invalid_content_type_returns_fallback(self, mock_llm):
        """Invalid content type from LLM is caught; fallback is returned."""
        result = process_text("invalid content text", "summary")
        assert result["status"] == "fallback"
        assert "Сервис генерации" in result["result"]
