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


def test_blank_question_is_rejected() -> None:
    """Regression test: five spaces used to pass the three-character minimum."""
    with pytest.raises(ValidationError, match="at least 3 characters"):
        AskRequest(question="     ")


def test_outer_spaces_are_removed_from_the_question() -> None:
    assert AskRequest(question="  Leave days?  ").question == "Leave days?"
