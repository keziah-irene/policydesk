from functools import partial

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import ConfigError, load_settings
from app.main import app, get_http_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_documents_lists_clean_records(client: TestClient) -> None:
    response = client.get("/documents")
    assert response.status_code == 200
    assert len(response.json()) == 12
    assert response.json()[2]["effective_date"] == "2025-04-15"


def test_documents_filters_by_department(client: TestClient) -> None:
    documents = client.get("/documents", params={"department": "finance"}).json()
    assert len(documents) == 4
    assert {doc["department"] for doc in documents} == {"Finance"}


def test_holidays_route_returns_holidays(client: TestClient) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v4/Holidays/GB/2026"
        holiday = {
            "date": "2026-04-03",
            "name": "Good Friday",
            "countryCode": "GB",
            "nationalHoliday": True,
            "subdivisionCodes": None,
            "holidayTypes": ["Public"],
        }
        return httpx.Response(200, json=[holiday])

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_http_client] = lambda: mock_client
    try:
        response = client.get("/holidays/gb/2026")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == [
        {
            "date": "2026-04-03",
            "name": "Good Friday",
            "country_code": "GB",
            "national_holiday": True,
            "subdivision_codes": None,
            "holiday_types": ["Public"],
        }
    ]


def test_unknown_department_returns_404(client: TestClient) -> None:
    response = client.get("/documents", params={"department": "Legal"})
    assert response.status_code == 404
    assert response.json() == {"detail": "Unknown department: Legal"}


@pytest.mark.parametrize(
    ("api_status", "expected_status", "detail"),
    [
        (404, 502, "The holiday API returned status 404"),
        (400, 422, "The holiday API does not cover 2026"),
    ],
    ids=["api_failure", "unsupported_year"],
)
def test_holiday_api_errors_are_reported(
    client: TestClient, api_status: int, expected_status: int, detail: str
) -> None:
    mock_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(api_status))
    )
    app.dependency_overrides[get_http_client] = lambda: mock_client
    try:
        response = client.get("/holidays/GB/2026")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == expected_status
    assert response.json() == {"detail": detail}


def test_unmocked_requests_are_blocked(client: TestClient) -> None:
    with pytest.raises(RuntimeError, match="Mock it instead"):
        client.get("/holidays/GB/2026")


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("GET", "/holidays/GBR/2026", None),
        ("GET", "/holidays/GB/1500", None),
        ("GET", "/holidays/GB/next", None),
        ("POST", "/ask", {}),
        ("POST", "/ask", {"question": "Hi"}),
        ("POST", "/ask", {"question": "     "}),
        ("POST", "/ask", {"question": "a" * 501}),
        ("POST", "/ask/stream", {"messages": []}),
        ("POST", "/ask/stream", {"messages": [{"role": "assistant", "content": "Hello"}]}),
        ("POST", "/ask/stream", {"messages": [{"role": "system", "content": "Hello"}]}),
    ],
    ids=[
        "country",
        "year_range",
        "year_text",
        "no_question",
        "short",
        "blank",
        "long",
        "no_messages",
        "last_message_not_user",
        "system_message",
    ],
)
def test_invalid_input_returns_422(
    client: TestClient, method: str, url: str, body: dict[str, object] | None
) -> None:
    assert client.request(method, url, json=body).status_code == 422


def test_app_does_not_start_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("app.main.load_settings", partial(load_settings, env_file=None))
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"), TestClient(app):
        pass
