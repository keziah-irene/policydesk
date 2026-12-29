import io
import json
import logging
from typing import Any

import httpx
import pytest
from conftest import MockClaude
from fastapi.testclient import TestClient
from test_ask import CHAT, QUESTION, answer_reply, stream_reply
from test_holidays import fetch, time_out, waits

from app.holidays import HolidayServiceError, UnsupportedYearError
from app.logs import REQUEST_ID, JsonFormatter

__all__ = ["waits"]  # a fixture shared with the holiday tests


@pytest.fixture
def log_lines() -> Any:
    """Collect the app's log lines as they would appear in the terminal."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("app")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield lambda: [json.loads(line) for line in stream.getvalue().splitlines()]
    logger.removeHandler(handler)
    logger.setLevel(level)


def test_a_line_break_cannot_fake_a_log_line(log_lines: Any) -> None:
    logging.getLogger("app.test").warning("first\nsecond", extra={"count": 2})
    [line] = log_lines()
    assert (line["message"], line["count"], line["level"]) == ("first\nsecond", 2, "WARNING")
    assert line["request_id"] is None and "args" not in line


@pytest.mark.parametrize(
    ("url", "body", "events"),
    [
        ("/ask", QUESTION, ["Claude call", "Question finished", "Request finished"]),
        ("/ask/stream", CHAT, ["Claude call", "Request finished"]),
    ],
)
def test_the_lines_of_a_request_share_an_id_and_no_private_text(
    client: TestClient, mock_claude: MockClaude, log_lines: Any, url: str, body: dict[str, Any],
    events: list[str],
) -> None:
    mock_claude(answer_reply() if url == "/ask" else stream_reply("24 days."))
    response = client.post(f"{url}?note=secret", json=body)
    lines = log_lines()
    assert [line["message"] for line in lines] == events
    assert {line["request_id"] for line in lines} == {response.headers["x-request-id"]}
    assert (lines[-1]["path"], lines[-1]["status"]) == (url, 200)
    text = json.dumps(lines)
    assert not any(private in text for private in ("leave days", "24 days", "secret"))
    assert REQUEST_ID.get() is None


def test_each_request_has_its_own_id_and_errors_keep_their_status(
    client: TestClient, log_lines: Any
) -> None:
    ids = {client.get(url).headers["x-request-id"] for url in ("/health", "/documents?department=x")}
    assert len(ids) == 2
    assert [line["status"] for line in log_lines()] == [200, 404]


def test_an_unexpected_error_is_logged_as_500(client: TestClient, log_lines: Any) -> None:
    with pytest.raises(RuntimeError):
        client.get("/holidays/GB/2026")  # refused, because it is not mocked
    assert log_lines()[-1]["status"] == 500


def test_the_reason_for_a_holiday_failure_is_logged(waits: list[float], log_lines: Any) -> None:
    with pytest.raises(HolidayServiceError):
        fetch(time_out)
    *retries, last = log_lines()
    assert [(line["attempt"], line["reason"]) for line in retries] == [
        (1, "timeout"), (2, "timeout"), (3, "timeout"),
    ]
    assert last["message"] == "Holiday API call failed"
    assert (last["country"], last["year"], last["cause"]) == ("GB", 2026, "ReadTimeout")


@pytest.mark.parametrize(
    ("response", "error", "reason"),
    [
        (httpx.Response(204), HolidayServiceError, "no data for GB"),
        (httpx.Response(400), UnsupportedYearError, "does not cover 2026"),
        (httpx.Response(200, json=[{"name": "private"}]), HolidayServiceError, "unexpected data"),
    ],
)
def test_other_holiday_failures_are_logged_once(
    waits: list[float], log_lines: Any, response: httpx.Response, error: type[Exception], reason: str
) -> None:
    with pytest.raises(error):
        fetch(lambda request: response)
    [line] = log_lines()
    assert reason in line["reason"] and "private" not in json.dumps(line)
    if response.status_code == 200:
        assert "date" in line["problems"][0]
