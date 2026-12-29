"""Client for the Nager.Date public-holiday API (v4)."""

import asyncio
import logging

import httpx
from pydantic import TypeAdapter, ValidationError

from app.models import Holiday

logger = logging.getLogger(__name__)

BASE_URL = "https://nagerholidays.com/api/v4"
TIMEOUT_SECONDS = 5.0
# One wait before each retry, so three waits means up to three retries.
RETRY_WAITS_SECONDS = [0.5, 1.0, 2.0]

HOLIDAY_LIST = TypeAdapter(list[Holiday])


class HolidayServiceError(RuntimeError):
    """The holiday API could not provide a usable answer."""


class UnsupportedYearError(ValueError):
    """The holiday API does not cover the requested year."""


async def get_with_retry(client: httpx.AsyncClient, url: str) -> httpx.Response:
    """Send a GET request, retrying only on timeouts and 5xx responses."""
    for attempt, wait in enumerate([*RETRY_WAITS_SECONDS, None], start=1):
        try:
            # httpx limits each network step, so a slow reply could take far longer.
            # asyncio.timeout limits the whole attempt.
            async with asyncio.timeout(TIMEOUT_SECONDS):
                response = await client.get(url, timeout=TIMEOUT_SECONDS)
        except (httpx.TimeoutException, TimeoutError):
            if wait is None:
                raise
            reason = "timeout"
        else:
            if wait is None or not response.is_server_error:
                return response
            reason = f"status {response.status_code}"
        logger.warning(
            "Holiday API attempt failed, retrying",
            extra={"attempt": attempt, "reason": reason, "wait_seconds": wait},
        )
        await asyncio.sleep(wait)
    raise AssertionError("unreachable: the last attempt always returns or raises")


async def fetch_public_holidays(
    client: httpx.AsyncClient, country: str, year: int
) -> list[Holiday]:
    """Return a country's public holidays for one year, and log the reason if that fails."""
    try:
        return await request_holidays(client, country, year)
    except (HolidayServiceError, UnsupportedYearError) as error:
        cause = error.__cause__
        details = {
            "country": country.upper(),
            "year": year,
            "reason": str(error),
            "cause": type(cause).__name__ if cause else None,
        }
        if isinstance(cause, ValidationError):
            # Which fields were wrong, without copying the whole reply into the log.
            problems = cause.errors(include_input=False, include_url=False)[:3]
            details["problems"] = [f"{item['loc']}: {item['msg']}" for item in problems]
        logger.warning("Holiday API call failed", extra=details)
        raise


async def request_holidays(client: httpx.AsyncClient, country: str, year: int) -> list[Holiday]:
    try:
        response = await get_with_retry(client, f"{BASE_URL}/Holidays/{country.upper()}/{year}")
        # The year is the only input the API rejects with 400. Its range changes over time.
        if response.status_code == httpx.codes.BAD_REQUEST:
            raise UnsupportedYearError(f"The holiday API does not cover {year}")
        response.raise_for_status()
        # Known countries without data get 204, which must not look like "no holidays".
        if response.status_code == httpx.codes.NO_CONTENT:
            raise HolidayServiceError(f"The holiday API has no data for {country.upper()}")
        holidays = HOLIDAY_LIST.validate_json(response.content)
    except (httpx.TimeoutException, TimeoutError) as error:
        raise HolidayServiceError("The holiday API timed out") from error
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        raise HolidayServiceError(f"The holiday API returned status {status}") from error
    except httpx.RequestError as error:
        raise HolidayServiceError("The holiday API could not be reached") from error
    except ValidationError as error:
        raise HolidayServiceError("The holiday API returned unexpected data") from error
    # The API also lists other types, such as school holidays and observances.
    return [holiday for holiday in holidays if "Public" in holiday.holiday_types]
