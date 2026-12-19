from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm.client import LLMServiceError
from main import app
from services.processor import _cache

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clear_cache():
    """Очищаем модульный кэш перед каждым тестом."""
    _cache._store.clear()
    yield


class TestHealthEndpoint:
    """Tests for GET /api/health."""

    def test_health_returns_ok(self):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestProcessEndpoint:
    """Tests for POST /api/process."""

    # ── Validation errors (422) ────────────────────────────────────────

    def test_empty_text_returns_422(self):
        resp = client.post("/api/process", json={"text": "   "})
        assert resp.status_code == 422

    def test_too_short_text_returns_422(self):
        resp = client.post("/api/process", json={"text": "abc"})
        assert resp.status_code == 422

    def test_invalid_mode_returns_422(self):
        resp = client.post(
            "/api/process",
            json={"text": "hello world", "mode": "invalid"},
        )
        assert resp.status_code == 422

    # ── Successful responses (200) ─────────────────────────────────────

    @patch("services.processor._call_llm", return_value="mocked summary")
    def test_valid_request_returns_200(self, mock_llm):
        resp = client.post(
            "/api/process",
            json={"text": "hello world this is a test"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "result" in body
        assert "cached" in body

    @patch("services.processor._call_llm", return_value="mocked result")
    def test_second_call_is_cached(self, mock_llm):
        """Second identical call should return cached=True."""
        payload = {"text": "cacheable text here", "mode": "summary"}
        client.post("/api/process", json=payload)
        resp = client.post("/api/process", json=payload)
        assert resp.status_code == 200
        assert resp.json()["cached"] is True

    # ── Fallback (503) ─────────────────────────────────────────────────

    @pytest.mark.parametrize("mode", ["summary", "key_points"])
    @patch("services.processor._call_llm", side_effect=LLMServiceError("service unavailable"))
    def test_llm_unavailable_returns_503(self, mock_llm, mode):
        """When LLM is down, return 503 with fallback message."""
        resp = client.post(
            "/api/process",
            json={"text": "fallback test here", "mode": mode},
        )
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "fallback"
        assert "Сервис генерации" in body["result"]
