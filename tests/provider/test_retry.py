"""Tests for provider.base.post_with_retry."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from acai.provider.base import LLMRequestError, post_with_retry


def _resp(status, headers=None):
    r = MagicMock()
    r.status_code = status
    r.ok = status < 400
    r.headers = headers or {}
    return r


@patch("acai.provider.base.requests.post")
def test_returns_first_success(mock_post):
    mock_post.return_value = _resp(200)
    assert post_with_retry("http://x").status_code == 200
    assert mock_post.call_count == 1


@patch("acai.provider.base.requests.post")
def test_retries_transient_status_then_succeeds(mock_post):
    mock_post.side_effect = [_resp(503), _resp(429), _resp(200)]
    assert post_with_retry("http://x", attempts=3).status_code == 200
    assert mock_post.call_count == 3


@patch("acai.provider.base.requests.post")
def test_returns_last_transient_response_when_exhausted(mock_post):
    mock_post.return_value = _resp(503)
    resp = post_with_retry("http://x", attempts=2)
    assert resp.status_code == 503
    assert mock_post.call_count == 2


@patch("acai.provider.base.requests.post")
def test_does_not_retry_client_errors(mock_post):
    mock_post.return_value = _resp(400)
    assert post_with_retry("http://x", attempts=3).status_code == 400
    assert mock_post.call_count == 1


@patch("acai.provider.base.requests.post")
def test_connection_error_retried_then_raised(mock_post):
    mock_post.side_effect = requests.ConnectionError("refused")
    with pytest.raises(LLMRequestError, match="ConnectionError"):
        post_with_retry("http://x", attempts=3)
    assert mock_post.call_count == 3


@patch("acai.provider.base.requests.post")
def test_connection_error_recovers(mock_post):
    mock_post.side_effect = [requests.ConnectionError("refused"), _resp(200)]
    assert post_with_retry("http://x", attempts=3).status_code == 200
