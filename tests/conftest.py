import pytest


@pytest.fixture(autouse=True)
def mock_env():
    """
    Задаём тестовые значения LLM-переменных, чтобы тесты не падали
    с «LLM API key is not configured», когда в CI нет .env-файла.
    """
    from config.settings import settings

    settings.LLM_API_KEY = "test-key"
    settings.LLM_BASE_URL = "https://example.com"
    settings.LLM_MODEL = "test-model"

    yield

    # Восстанавливаем значения по умолчанию (пустые строки — дефолты)
    settings.LLM_API_KEY = ""
    settings.LLM_BASE_URL = ""
    settings.LLM_MODEL = ""
