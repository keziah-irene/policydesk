import pytest
from pydantic import ValidationError

from app.models import AskRequest


def test_ask_request_defaults() -> None:
    request = AskRequest(question="How many leave days do I get?")
    assert request.department is None
    assert request.include_superseded is False


@pytest.mark.parametrize("length", [3, 500])
def test_question_length_limits_are_inclusive(length: int) -> None:
    assert len(AskRequest(question="a" * length).question) == length


@pytest.mark.parametrize(
    "data",
    [{}, {"question": "Hi"}, {"question": "a" * 501}, {"question": None}],
    ids=["missing", "too_short", "too_long", "null"],
)
def test_invalid_ask_request_is_rejected(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AskRequest.model_validate(data)
