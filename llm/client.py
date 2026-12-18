import logging
from typing import Literal

import requests

from config.settings import settings

logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    """Custom exception for LLM service errors."""


def _build_messages(text: str, mode: Literal["summary", "key_points"]) -> list[dict]:
    """Build system + user messages for the LLM request."""

    system_prompt = (
        "Ты — краткий и точный помощник по обработке текста. "
        "Отвечай строго по делу, без вступлений и лишних слов."
    )

    if mode == "summary":
        user_prompt = (
            f"Проанализируй следующий текст и дай краткое резюме:\n\n{text}"
        )
    else:
        user_prompt = (
            f"Извлеки из следующего текста основные пункты (key points):\n\n{text}"
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def process_text(text: str, mode: Literal["summary", "key_points"] = "summary") -> str:
    """Send text to YandexGPT and return the model's response.

    Args:
        text: User text to process.
        mode: Processing mode — 'summary' or 'key_points'.

    Returns:
        The model's response as a string.

    Raises:
        LLMServiceError: On any LLM-related error (missing key, timeout,
            network error, or non-2xx response).
    """
    if not settings.LLM_API_KEY:
        raise LLMServiceError("LLM API key is not configured")

    messages = _build_messages(text, mode)

    payload = {
        "model": settings.LLM_MODEL,
        "messages": messages,
    }

    headers = {
        "Authorization": f"Bearer {settings.LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            url=settings.LLM_BASE_URL,
            json=payload,
            headers=headers,
            timeout=settings.LLM_TIMEOUT,
        )
    except requests.Timeout:
        raise LLMServiceError(
            f"LLM request timed out after {settings.LLM_TIMEOUT}s"
        )
    except requests.RequestException as exc:
        raise LLMServiceError(f"LLM request failed: {exc}")

    if response.status_code >= 400:
        body = response.text[:500]
        raise LLMServiceError(
            f"LLM returned status {response.status_code}: {body}"
        )

    try:
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMServiceError(f"Unexpected LLM response format: {exc}")
