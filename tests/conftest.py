import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import httpx2  # the Anthropic SDK's web client, installed with it
import pytest
from anthropic import Anthropic, DefaultHttpxClient
from fastapi.testclient import TestClient

from app import llm
from app.config import Settings
from app.documents import DocumentCatalogue
from app.main import CATALOGUE_PATH, app
from app.models import Chunk
from app.rag.retrieve import SearchOptions
from eval.caching import load_sample_chunks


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
    """A test client for the running app, using dummy settings and one sample chunk."""
    chunks = load_sample_chunks(DocumentCatalogue.load(CATALOGUE_PATH))

    def fake_retrieve(question: str, options: SearchOptions | None = None) -> list[Chunk]:
        return chunks

    monkeypatch.setattr("app.main.prepare_search", lambda: None)
    monkeypatch.setattr("app.main.retrieve", fake_retrieve)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-value")
    monkeypatch.setenv("CLAUDE_MODEL", "test-model")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def default_search_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Search with the default settings, whatever is in .env on this computer."""
    settings = Settings(anthropic_api_key="dummy-value", claude_model="test-model")
    defaults = {
        name: Settings.model_fields[name].default for name in ("search_results", "min_similarity")
    }
    settings = settings.model_copy(update=defaults)
    monkeypatch.setattr("app.rag.retrieve.get_settings", lambda: settings)


MockClaude = Callable[..., list[dict[str, Any]]]


@pytest.fixture
def mock_claude(monkeypatch: pytest.MonkeyPatch) -> MockClaude:
    """Make the real client return the given replies in turn, and record what was sent."""

    def set_replies(
        *replies: httpx2.Response, max_retries: int = 0, **changes: Any
    ) -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            sent.append(json.loads(request.content))
            return replies[len(sent) - 1]

        http_client = DefaultHttpxClient(transport=httpx2.MockTransport(handler))
        client = Anthropic(
            api_key="dummy-value", http_client=http_client, max_retries=max_retries
        )
        settings = Settings(
            anthropic_api_key="dummy-value",
            claude_model="test-model",
            # Token counts are estimated for other services, so no extra call is made.
            anthropic_base_url="https://claude.example",
            input_price_per_mtok=1,
            output_price_per_mtok=5,
        ).model_copy(update=changes)
        monkeypatch.setattr(llm, "get_client", lambda: client)
        monkeypatch.setattr(llm, "get_settings", lambda: settings)
        monkeypatch.setattr("app.conversation.get_settings", lambda: settings)
        monkeypatch.setattr("app.answers.get_settings", lambda: settings)
        monkeypatch.setattr("app.rag.reword.get_settings", lambda: settings)
        return sent

    return set_replies
