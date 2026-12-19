from unittest.mock import MagicMock, patch

import pytest
import requests

from llm.client import LLMServiceError, process_text


class TestProcessText:
    """Tests for llm.client.process_text."""

    @patch("llm.client.requests.post")
    def test_success_summary(self, mock_post):
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "Summary here"}}]
        }

        result = process_text("Some text here for summary", mode="summary")
        assert result == "Summary here"

    @patch("llm.client.requests.post")
    def test_success_key_points(self, mock_post):
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "- Point 1\n- Point 2"}}]
        }

        result = process_text("Some text here for key points", mode="key_points")
        assert result == "- Point 1\n- Point 2"

    @patch("llm.client.requests.post")
    def test_non_2xx_raises(self, mock_post):
        mock_post.return_value.status_code = 500
        mock_post.return_value.text = "Internal Server Error"

        with pytest.raises(LLMServiceError, match="status 500"):
            process_text("Some text here")

    @patch("llm.client.requests.post", side_effect=requests.Timeout)
    def test_timeout_raises_after_retries(self, _mock):
        """Timeout is retried 2 times, then raises LLMServiceError."""
        with pytest.raises(LLMServiceError, match="after 2 retries"):
            process_text("Some text here")

    @patch("llm.client.requests.post", side_effect=requests.RequestException("conn error"))
    def test_request_exception_raises(self, _mock):
        with pytest.raises(LLMServiceError, match="LLM request failed"):
            process_text("Some text here")

    @patch("llm.client.settings", LLM_API_KEY="")
    def test_missing_key_raises(self, _mock_settings):
        with pytest.raises(LLMServiceError, match="not configured"):
            process_text("Some text here")


# ====================================================================== #
#  Retry tests                                                            #
# ====================================================================== #
class TestRetry:
    """Tests for retry logic on transient errors."""

    @patch("llm.client.time.sleep")
    @patch("llm.client.requests.post")
    def test_retry_on_503_succeeds_after_retries(self, mock_post, mock_sleep):
        """HTTP 503 is retried; after 2 retries success."""
        responses = [
            MagicMock(status_code=503, text="Service Unavailable"),
            MagicMock(status_code=503, text="Service Unavailable"),
            MagicMock(
                status_code=200,
                json=MagicMock(
                    return_value={
                        "choices": [
                            {"message": {"role": "assistant", "content": "OK"}}
                        ]
                    }
                ),
            ),
        ]
        mock_post.side_effect = responses

        result = process_text("retry test text here", mode="summary")
        assert result == "OK"
        assert mock_post.call_count == 3
        assert mock_sleep.call_count == 2

    @patch("llm.client.requests.post")
    def test_no_retry_on_401(self, mock_post):
        """HTTP 401 is NOT retried — immediate LLMServiceError."""
        mock_post.return_value.status_code = 401
        mock_post.return_value.text = "Unauthorized"

        with pytest.raises(LLMServiceError, match="status 401"):
            process_text("auth test text here", mode="summary")

        assert mock_post.call_count == 1

    @patch("llm.client.requests.post")
    def test_no_retry_on_403(self, mock_post):
        """HTTP 403 is NOT retried — immediate LLMServiceError."""
        mock_post.return_value.status_code = 403
        mock_post.return_value.text = "Forbidden"

        with pytest.raises(LLMServiceError, match="status 403"):
            process_text("auth test text here", mode="summary")

        assert mock_post.call_count == 1

    @patch("llm.client.requests.post")
    def test_no_retry_on_400(self, mock_post):
        """HTTP 400 is NOT retried — immediate LLMServiceError."""
        mock_post.return_value.status_code = 400
        mock_post.return_value.text = "Bad Request"

        with pytest.raises(LLMServiceError, match="status 400"):
            process_text("bad request test here", mode="summary")

        assert mock_post.call_count == 1

    @patch("llm.client.time.sleep")
    @patch("llm.client.requests.post")
    def test_retry_on_timeout_succeeds_after_retries(self, mock_post, mock_sleep):
        """Timeout is retried; after 2 retries success."""
        responses = [
            MagicMock(
                status_code=200,
                json=MagicMock(
                    return_value={
                        "choices": [
                            {"message": {"role": "assistant", "content": "OK"}}
                        ]
                    }
                ),
            ),
        ]
        mock_post.side_effect = [requests.Timeout(), requests.Timeout(), responses[0]]

        result = process_text("timeout retry test here", mode="summary")
        assert result == "OK"
        assert mock_post.call_count == 3
        assert mock_sleep.call_count == 2

    @patch("llm.client.requests.post")
    def test_no_retry_on_422(self, mock_post):
        """HTTP 422 is NOT retried — immediate LLMServiceError."""
        mock_post.return_value.status_code = 422
        mock_post.return_value.text = "Unprocessable Entity"

        with pytest.raises(LLMServiceError, match="status 422"):
            process_text("422 test text here", mode="summary")

        assert mock_post.call_count == 1


# ====================================================================== #
#  Invalid content type tests                                             #
# ====================================================================== #
class TestInvalidContentType:
    """Tests for invalid content type from LLM response."""

    @patch("llm.client.requests.post")
    def test_content_is_list_raises(self, mock_post):
        """content as a list → LLMServiceError."""
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": ["not-a-string"]}}]
        }

        with pytest.raises(LLMServiceError, match="Invalid content type"):
            process_text("list content test here", mode="summary")

    @patch("llm.client.requests.post")
    def test_content_is_int_raises(self, mock_post):
        """content as an int → LLMServiceError."""
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": 123}}]
        }

        with pytest.raises(LLMServiceError, match="Invalid content type"):
            process_text("int content test here", mode="summary")

    @patch("llm.client.requests.post")
    def test_content_is_none_raises(self, mock_post):
        """content as None → LLMServiceError."""
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": None}}]
        }

        with pytest.raises(LLMServiceError, match="Invalid content type"):
            process_text("none content test here", mode="summary")

    @patch("llm.client.requests.post")
    def test_valid_string_content_succeeds(self, mock_post):
        """Valid string content → success."""
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "All good"}}]
        }

        result = process_text("valid content test here", mode="summary")
        assert result == "All good"
