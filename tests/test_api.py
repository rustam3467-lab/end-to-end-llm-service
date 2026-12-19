from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm.client import LLMServiceError
from main import app
from services.processor import _cache

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clear_cache():
    """Очищаем модульный кэш перед каждым тестом, чтобы они не влияли друг на друга."""
    _cache._store.clear()
    yield


# ====================================================================== #
#  Тест 1 — корректный запрос -> 200                                      #
# ====================================================================== #
class TestSuccessResponse:
    def test_post_process_returns_200(self):
        """Корректный запрос на POST /process возвращает статус 200 и ожидаемый текст."""
        expected = "Это краткое резюме вашего текста."

        with patch("services.processor._call_llm", return_value=expected):
            resp = client.post(
                "/api/process",
                json={"text": "Это тестовый текст для проверки работы сервиса", "mode": "summary"},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["result"] == expected
        assert body["cached"] is False


# ====================================================================== #
#  Тест 2 — некорректный ввод -> 422                                     #
# ====================================================================== #
class TestValidationError:
    def test_empty_text_returns_422(self):
        """Пустой текст -> ошибка валидации 422."""
        resp = client.post("/api/process", json={"text": "   "})
        assert resp.status_code == 422
        assert "detail" in resp.json()

    def test_too_short_text_returns_422(self):
        """Текст короче 5 символов -> 422."""
        resp = client.post("/api/process", json={"text": "abc"})
        assert resp.status_code == 422

    def test_invalid_mode_returns_422(self):
        """Недопустимый mode -> 422."""
        resp = client.post(
            "/api/process",
            json={"text": "hello world this is a test", "mode": "invalid"},
        )
        assert resp.status_code == 422


# ====================================================================== #
#  Тест 3 — сбой LLM -> fallback 503                                    #
# ====================================================================== #
class TestFallback:
    def test_llm_error_returns_503(self):
        """Сбой внешнего вызова LLM (LLMServiceError) -> fallback-ответ со статусом 503."""
        with patch(
            "services.processor._call_llm",
            side_effect=LLMServiceError("connection refused"),
        ):
            resp = client.post(
                "/api/process",
                json={"text": "hello world this is a test", "mode": "summary"},
            )

        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "fallback"
        assert "Сервис генерации временно недоступен" in body["result"]


# ====================================================================== #
#  Тест 4 — кэширование                                                   #
# ====================================================================== #
class TestCaching:
    def test_second_identical_request_hits_cache(self):
        """Повторный идентичный запрос -> кэш ("cached": True), LLM вызван только 1 раз."""
        call_count = 0

        def counting_llm(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return "Результат от LLM"

        with patch("services.processor._call_llm", side_effect=counting_llm):
            # Первый запрос — cache miss, LLM вызывается
            resp1 = client.post(
                "/api/process",
                json={"text": "идентичный текст для кэша", "mode": "summary"},
            )
            assert resp1.status_code == 200
            assert resp1.json()["cached"] is False

            # Второй запрос — cache hit, LLM больше не вызывается
            resp2 = client.post(
                "/api/process",
                json={"text": "идентичный текст для кэша", "mode": "summary"},
            )
            assert resp2.status_code == 200
            assert resp2.json()["cached"] is True

        # LLM был вызван ровно один раз
        assert call_count == 1

    def test_different_mode_misses_cache(self):
        """Разный mode -> отдельный cache miss, LLM вызывается заново."""
        call_count = 0

        def counting_llm(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return f"Результат {kwargs.get('mode', 'unknown')}"

        with patch("services.processor._call_llm", side_effect=counting_llm):
            resp1 = client.post(
                "/api/process",
                json={"text": "общий текст", "mode": "summary"},
            )
            assert resp1.status_code == 200
            assert resp1.json()["cached"] is False

            resp2 = client.post(
                "/api/process",
                json={"text": "общий текст", "mode": "key_points"},
            )
            assert resp2.status_code == 200
            assert resp2.json()["cached"] is False

        # LLM вызван дважды — для каждого mode отдельно
        assert call_count == 2
