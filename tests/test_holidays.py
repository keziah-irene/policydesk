import asyncio
from collections.abc import Callable

import httpx
import pytest

from app.holidays import (
    HolidayServiceError,
    UnsupportedYearError,
    fetch_public_holidays,
)
from app.models import Holiday

GOOD_FRIDAY = {
    "date": "2026-04-03",
    "name": "Good Friday",
    "countryCode": "GB",
    "nationalHoliday": True,
    "subdivisionCodes": None,
    "holidayTypes": ["Public"],
}
Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waits between attempts instead of sleeping."""
    recorded: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr("app.holidays.asyncio.sleep", fake_sleep)
    return recorded


def fetch(handler: Handler) -> list[Holiday]:
    async def run() -> list[Holiday]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_public_holidays(client, "GB", 2026)

    return asyncio.run(run())


def time_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("too slow", request=request)


def refuse_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def test_each_attempt_has_a_five_second_timeout(waits: list[float]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert set(request.extensions["timeout"].values()) == {5.0}
        return httpx.Response(200, json=[GOOD_FRIDAY])

    assert [holiday.name for holiday in fetch(handler)] == ["Good Friday"]
    assert waits == []


def test_slow_reply_is_stopped_at_the_time_limit(
    waits: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never_finish(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(never_finish)) as client:
            await fetch_public_holidays(client, "GB", 2026)

    monkeypatch.setattr("app.holidays.TIMEOUT_SECONDS", 0.01)
    with pytest.raises(HolidayServiceError, match="timed out"):
        asyncio.run(asyncio.wait_for(run(), timeout=5))
    assert waits == [0.5, 1.0, 2.0]


def test_year_rejected_by_the_api_is_reported(waits: list[float]) -> None:
    with pytest.raises(UnsupportedYearError, match="does not cover 2026"):
        fetch(lambda request: httpx.Response(400))
    assert waits == []


def test_only_public_holidays_are_returned(waits: list[float]) -> None:
    school = GOOD_FRIDAY | {"name": "Half term", "holidayTypes": ["School"]}
    holidays = fetch(lambda request: httpx.Response(200, json=[GOOD_FRIDAY, school]))
    assert [holiday.name for holiday in holidays] == ["Good Friday"]


def test_recovers_after_a_timeout_and_a_server_error(waits: list[float]) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return time_out(request)
        return httpx.Response(503 if calls == 2 else 200, json=[GOOD_FRIDAY])

    assert len(fetch(handler)) == 1
    assert waits == [0.5, 1.0]


@pytest.mark.parametrize(
    ("handler", "message"),
    [(time_out, "timed out"), (lambda request: httpx.Response(500), "status 500")],
    ids=["timeout", "server_error"],
)
def test_gives_up_after_three_retries(waits: list[float], handler: Handler, message: str) -> None:
    with pytest.raises(HolidayServiceError, match=message):
        fetch(handler)
    assert waits == [0.5, 1.0, 2.0]


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (lambda request: httpx.Response(404), "status 404"),
        (lambda request: httpx.Response(204), "no data for GB"),
        (refuse_connection, "could not be reached"),
        (lambda request: httpx.Response(200, text="not JSON"), "unexpected data"),
    ],
    ids=["not_found", "no_data", "connection_error", "bad_data"],
)
def test_other_failures_are_not_retried(waits: list[float], handler: Handler, message: str) -> None:
    with pytest.raises(HolidayServiceError, match=message):
        fetch(handler)
    assert waits == []
