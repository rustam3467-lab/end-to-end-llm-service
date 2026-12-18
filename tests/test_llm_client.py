from unittest.mock import patch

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
    def test_timeout_raises(self, _mock):
        with pytest.raises(LLMServiceError, match="timed out"):
            process_text("Some text here")

    @patch("llm.client.requests.post", side_effect=requests.RequestException("conn error"))
    def test_request_exception_raises(self, _mock):
        with pytest.raises(LLMServiceError, match="LLM request failed"):
            process_text("Some text here")

    @patch("llm.client.settings", LLM_API_KEY="")
    def test_missing_key_raises(self, _mock_settings):
        with pytest.raises(LLMServiceError, match="not configured"):
            process_text("Some text here")
