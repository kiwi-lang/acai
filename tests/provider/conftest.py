import pytest


@pytest.fixture(autouse=True)
def _no_retry_backoff(monkeypatch):
    """Retries in provider tests should not sleep."""
    monkeypatch.setenv("ACAI_LLM_RETRY_BACKOFF", "0")
