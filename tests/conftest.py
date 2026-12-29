from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def block_real_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that would send a real web request instead of using a mock."""

    async def refuse(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        raise RuntimeError(f"Test tried to call {request.url}. Mock it instead.")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A test client for the running app, using a dummy API key."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-value")
    with TestClient(app) as test_client:
        yield test_client
