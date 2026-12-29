from collections.abc import Iterator

import httpx
import httpx2  # the Anthropic SDK's web client, installed with it
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def block_real_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that would send a real web request instead of using a mock."""

    async def refuse(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        raise RuntimeError(f"Test tried to call {request.url}. Mock it instead.")

    def refuse_sync(self: httpx2.HTTPTransport, request: httpx2.Request) -> httpx2.Response:
        raise RuntimeError(f"Test tried to call {request.url}. Mock it instead.")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse)
    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", refuse_sync)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A test client for the running app, using dummy settings."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-value")
    monkeypatch.setenv("CLAUDE_MODEL", "test-model")
    with TestClient(app) as test_client:
        yield test_client
