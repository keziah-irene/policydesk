import httpx2
import pytest
from conftest import MockClaude

from app.rag.reword import Style, reword


def reply(text: str, stop_reason: str = "end_turn") -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        },
    )


@pytest.mark.parametrize(
    ("style", "text", "queries"),
    [
        ("rewrite", "Leave notice period\n", ["Leave notice period"]),
        ("multi_query", "One\n\n Two \nThree", ["How long?", "One", "Two", "Three"]),
    ],
)
def test_the_queries_are_read_from_the_reply(
    mock_claude: MockClaude, style: Style, text: str, queries: list[str]
) -> None:
    sent = mock_claude(reply(text))
    result = reword("How long?", style)
    assert result.queries == queries
    assert not result.failed
    assert result.cost_usd == pytest.approx(0.002)
    assert sent[0]["messages"][0]["content"][0]["text"] == "<question>\nHow long?\n</question>"


@pytest.mark.parametrize(
    ("style", "text", "stop_reason"),
    [
        ("rewrite", "", "end_turn"),
        ("rewrite", "One\nTwo", "end_turn"),
        ("multi_query", "One\nTwo", "end_turn"),
        ("multi_query", "One\nTwo\nThr", "max_tokens"),
        ("rewrite", "One", "refusal"),
    ],
)
def test_an_unusable_reply_falls_back_to_the_question(
    mock_claude: MockClaude, style: Style, text: str, stop_reason: str
) -> None:
    mock_claude(reply(text, stop_reason))
    result = reword("How long?", style)
    assert result.queries == ["How long?"]
    assert result.failed
