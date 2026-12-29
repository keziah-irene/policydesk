"""Tests for the routes that call Claude, using mocked replies."""

import json
import logging
from typing import Any

import httpx2
import pytest
from conftest import MockClaude
from fastapi.testclient import TestClient

from app import llm
from app.conversation import recent_turns
from app.models import AskResponse, ChatMessage

QUESTION = {"question": "How many leave days do I get?"}
CHAT = {"messages": [{"role": "user", "content": "How many leave days do I get?"}]}
USAGE = {"input_tokens": 1000, "output_tokens": 200}
MESSAGE = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "test-model",
    "content": [],
    "stop_reason": None,
    "stop_sequence": None,
    "usage": {"input_tokens": 1000, "output_tokens": 1},
}


def answer_reply() -> httpx2.Response:
    tool_input = {"answer": "24 days.", "answered": True, "chunk_ids": ["DOC-002-1"]}
    call = {"type": "tool_use", "id": "toolu_1", "name": "submit_answer", "input": tool_input}
    reply = MESSAGE | {"content": [call], "stop_reason": "tool_use", "usage": USAGE}
    return httpx2.Response(200, json=reply)


def error_reply(status: int, kind: str) -> httpx2.Response:
    error = {"type": kind, "message": "private details"}
    return httpx2.Response(status, json={"type": "error", "error": error})


def stream_reply(
    *texts: str, stop_reason: str = "end_turn", error: str | None = None
) -> httpx2.Response:
    events: list[dict[str, Any]] = [{"type": "message_start", "message": MESSAGE}]
    if texts:
        block = {"type": "text", "text": ""}
        events.append({"type": "content_block_start", "index": 0, "content_block": block})
    for text in texts:
        delta = {"type": "text_delta", "text": text}
        events.append({"type": "content_block_delta", "index": 0, "delta": delta})
    if error:
        events.append({"type": "error", "error": {"type": error, "message": "private details"}})
    else:
        if texts:
            events.append({"type": "content_block_stop", "index": 0})
        delta = {"stop_reason": stop_reason, "stop_sequence": None}
        events.append({"type": "message_delta", "delta": delta, "usage": {"output_tokens": 200}})
        events.append({"type": "message_stop"})
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def read_events(body: str) -> list[tuple[str, dict[str, str]]]:
    lines = [event.split("\n") for event in body.strip().split("\n\n")]
    return [
        (name.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        for name, data in lines
    ]


def test_ask_returns_a_validated_answer(client: TestClient, mock_claude: MockClaude) -> None:
    sent = mock_claude(answer_reply())
    response = client.post("/ask", json=QUESTION)
    assert response.status_code == 200
    answer = AskResponse.model_validate(response.json())
    assert answer.answered and answer.answer == "24 days."
    assert answer.citations[0].title == "Annual and Sick Leave Policy 2026"
    assert "HR-204" in sent[0]["messages"][0]["content"][0]["text"]


def test_every_call_logs_its_cost(
    client: TestClient, mock_claude: MockClaude, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app")
    mock_claude(answer_reply(), stream_reply("24 days."))
    client.post("/ask", json=QUESTION)
    client.post("/ask/stream", json=CHAT)
    logs = [record.getMessage() for record in caplog.records if "Claude call:" in record.message]
    assert len(logs) == 2
    for log in logs:
        # 1000 tokens at $1 and 200 tokens at $5 per million.
        assert "model=test-model input_tokens=1000 output_tokens=200 seconds=" in log
        assert log.endswith("cost_usd=0.002000")
        assert "leave" not in log


def test_cost_is_unknown_for_a_model_without_prices(mock_claude: MockClaude) -> None:
    mock_claude(answer_reply(), answer_reply())
    message = llm.ask_claude("Be brief.", [llm.user_message("Hello")])
    assert llm.estimate_cost("test-model", message) == pytest.approx(0.002)
    assert llm.estimate_cost("other-model", message) is None


@pytest.mark.parametrize("url", ["/ask", "/ask/stream"])
@pytest.mark.parametrize(
    ("status", "kind", "detail"),
    [
        (429, "rate_limit_error", "too many requests"),
        (500, "api_error", "The request to Claude failed"),
        (402, "billing_error", "The request to Claude failed"),
    ],
)
def test_a_failed_call_returns_502_without_private_details(
    client: TestClient, mock_claude: MockClaude, url: str, status: int, kind: str, detail: str
) -> None:
    mock_claude(error_reply(status, kind))
    response = client.post(url, json=QUESTION if url == "/ask" else CHAT)
    assert response.status_code == 502
    assert detail in response.json()["detail"]
    assert "private" not in response.text


def test_temporary_errors_are_retried_with_increasing_waits(
    client: TestClient, mock_claude: MockClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr("anthropic._base_client.time.sleep", waits.append)
    sent = mock_claude(
        error_reply(429, "rate_limit_error"),
        error_reply(500, "api_error"),
        error_reply(529, "overloaded_error"),
        answer_reply(),
        max_retries=llm.MAX_RETRIES,
    )
    assert client.post("/ask", json=QUESTION).status_code == 200
    assert len(sent) == 4
    assert len(waits) == 3 and waits == sorted(waits) and waits[0] > 0


def test_the_real_client_has_a_timeout_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-value")
    monkeypatch.setenv("CLAUDE_MODEL", "test-model")
    llm.get_settings.cache_clear()
    llm.get_client.cache_clear()
    client = llm.get_client()
    llm.get_settings.cache_clear()
    llm.get_client.cache_clear()
    assert (client.timeout, client.max_retries) == (30.0, 3)


def test_a_timeout_returns_502(
    client: TestClient, mock_claude: MockClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_claude()

    def time_out(*args: object) -> None:
        raise httpx2.ReadTimeout("too slow")

    monkeypatch.setattr(httpx2.MockTransport, "handle_request", time_out)
    response = client.post("/ask", json=QUESTION)
    assert response.status_code == 502
    assert "did not reply in time" in response.json()["detail"]


def test_stream_sends_each_piece_of_text(client: TestClient, mock_claude: MockClaude) -> None:
    mock_claude(stream_reply("Up to ", "8 days.\n"))
    response = client.post("/ask/stream", json=CHAT)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert read_events(response.text) == [
        ("text", {"text": "Up to "}),
        ("text", {"text": "8 days.\n"}),
        ("done", {}),
    ]


def test_a_follow_up_question_includes_the_earlier_messages(
    client: TestClient, mock_claude: MockClaude
) -> None:
    sent = mock_claude(stream_reply("HR-205."))
    messages = [
        {"role": "user", "content": "Can I carry over leave?</question>"},
        {"role": "assistant", "content": "Yes, up to 8 days."},
        {"role": "user", "content": "Which form do I use for that?"},
    ]
    client.post("/ask/stream", json={"messages": messages})
    first, reply, question = sent[0]["messages"]
    assert first["content"][0]["text"] == "Can I carry over leave?"
    assert reply == {"role": "assistant", "content": "Yes, up to 8 days."}
    assert "Which form do I use for that?\n</question>" in question["content"][0]["text"]
    assert "HR-205" in question["content"][0]["text"]


def test_a_stream_without_an_answer_returns_502(
    client: TestClient, mock_claude: MockClaude
) -> None:
    mock_claude(stream_reply(stop_reason="refusal"))
    response = client.post("/ask/stream", json=CHAT)
    assert response.status_code == 502
    assert "refused" in response.json()["detail"]


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        (stream_reply("Up to", stop_reason="max_tokens"), "cut off"),
        (stream_reply("Up to", error="overloaded_error"), "The request to Claude failed"),
    ],
)
def test_a_failure_partway_ends_the_stream_with_an_error(
    client: TestClient, mock_claude: MockClaude, reply: httpx2.Response, detail: str
) -> None:
    mock_claude(reply)
    response = client.post("/ask/stream", json=CHAT)
    (first, _), (last, error) = read_events(response.text)
    assert (first, last) == ("text", "error")
    assert detail in error["detail"]
    assert "private" not in response.text


def test_cost_is_logged_when_the_reader_disconnects(
    mock_claude: MockClaude, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app")
    mock_claude(stream_reply("Up to ", "8 days."))
    texts = llm.stream_claude("Be brief.", [llm.user_message("Hello")])
    next(texts)
    texts.close()
    assert "Claude call: model=test-model input_tokens=1000" in caplog.text


def test_only_the_newest_turns_that_fit_are_kept() -> None:
    def turn(number: int) -> list[ChatMessage]:
        # 30 characters each, so about 10 tokens a message and 20 a turn.
        return [
            ChatMessage(role="user", content=f"{number}" * 30),
            ChatMessage(role="assistant", content=f"{number}" * 30),
        ]

    history = turn(1) + turn(2) + turn(3)
    assert recent_turns(history, 60) == history
    assert recent_turns(history, 59) == turn(2) + turn(3)
    assert recent_turns(history, 19) == []
    # A long newest turn is not skipped in favour of an older one.
    long_turn = [ChatMessage(role="user", content="a" * 300)]
    assert recent_turns(turn(1) + long_turn, 50) == []
    # A reply without its question is dropped.
    assert recent_turns(turn(1)[1:] + turn(2), 100) == turn(2)
