from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A test client for the running app, using a dummy API key."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-value")
    with TestClient(app) as test_client:
        yield test_client
