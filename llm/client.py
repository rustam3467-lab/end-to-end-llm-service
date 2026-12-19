import logging
import time
from typing import Literal

import requests

from config.settings import settings

logger = logging.getLogger(__name__)

# Retry configuration
_MAX_RETRIES = 2
_RETRY_BACKOFF = [0.5, 1.0]

# Transient errors that warrant a retry
_RETRYABLE_EXCEPTIONS = (requests.Timeout, requests.ConnectionError)


def _is_retryable_status(status_code: int) -> bool:
    """Return True for HTTP statuses that are transient and worth retrying."""
    return status_code in (429, 500, 502, 503, 504)


def _is_non_retryable_status(status_code: int) -> bool:
    """Return True for client errors that should NOT be retried."""
    return status_code in (400, 401, 403, 404, 422)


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

    Implements retry with exponential backoff for transient errors
    (Timeout, ConnectionError, 429, 5xx). No retry for auth/client errors.

    Args:
        text: User text to process.
        mode: Processing mode — 'summary' or 'key_points'.

    Returns:
        The model's response as a string.

    Raises:
        LLMServiceError: On any LLM-related error.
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

    last_exc: Exception | None = None

    for attempt in range(_MAX_RETRIES + 1):
        try:
            response = requests.post(
                url=settings.LLM_BASE_URL,
                json=payload,
                headers=headers,
                timeout=settings.LLM_TIMEOUT,
            )
        except _RETRYABLE_EXCEPTIONS as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                delay = _RETRY_BACKOFF[attempt]
                logger.warning(
                    "Transient error (attempt %d/%d): %s — retrying in %.1fs",
                    attempt + 1,
                    _MAX_RETRIES,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)
                continue
            raise LLMServiceError(
                f"LLM request failed after {_MAX_RETRIES} retries: {exc}"
            )
        except requests.RequestException as exc:
            raise LLMServiceError(f"LLM request failed: {exc}")

        # ── Status code handling ───────────────────────────────────
        if response.status_code >= 400:
            body = response.text[:500]

            if _is_non_retryable_status(response.status_code):
                raise LLMServiceError(
                    f"LLM returned status {response.status_code}: {body}"
                )

            if _is_retryable_status(response.status_code):
                last_exc = RuntimeError(f"HTTP {response.status_code}: {body}")
                if attempt < _MAX_RETRIES:
                    delay = _RETRY_BACKOFF[attempt]
                    logger.warning(
                        "Transient HTTP %d (attempt %d/%d) — retrying in %.1fs",
                        response.status_code,
                        attempt + 1,
                        _MAX_RETRIES,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise LLMServiceError(
                    f"LLM returned status {response.status_code} after "
                    f"{_MAX_RETRIES} retries: {body}"
                )

            # Other 4xx — no retry
            raise LLMServiceError(
                f"LLM returned status {response.status_code}: {body}"
            )

        # ── Response parsing ───────────────────────────────────────
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise LLMServiceError(f"Unexpected LLM response format: {exc}")

        if not isinstance(content, str):
            raise LLMServiceError("Invalid content type from LLM")

        return content

    # Should not reach here, but just in case
    raise LLMServiceError(
        f"LLM request failed after {_MAX_RETRIES} retries: {last_exc}"
    )
