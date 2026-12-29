"""Tests for the routes that call Claude, using mocked replies."""

import json
import logging
from typing import Any

import httpx2
import pytest
from conftest import MockClaude
from fastapi.testclient import TestClient

from app import llm
from app.answers import SUBMIT_ANSWER_TOOL
from app.conversation import recent_turns
from app.documents import DocumentCatalogue
from app.main import CATALOGUE_PATH
from app.models import AskResponse, ChatMessage, Chunk
from app.prompt_loader import ABSTAIN_ANSWER, build_prompt
from app.rag.retrieve import SearchOptions
from eval import caching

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


def claude_calls(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [vars(record) for record in caplog.records if record.message == "Claude call"]


def test_every_call_logs_its_cost(
    client: TestClient, mock_claude: MockClaude, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app")
    mock_claude(answer_reply(), stream_reply("24 days."))
    client.post("/ask", json=QUESTION)
    client.post("/ask/stream", json=CHAT)
    logs = claude_calls(caplog)
    assert len(logs) == 2
    for log in logs:
        # 1000 tokens at $1 and 200 tokens at $5 per million.
        assert (log["model"], log["input_tokens"], log["output_tokens"]) == ("test-model", 1000, 200)
        assert (log["cache_write_tokens"], log["cost_usd"]) == (0, 0.002)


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
        max_retries=3,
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


def test_both_routes_search_with_the_question(
    client: TestClient, mock_claude: MockClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    searched: list[str] = []

    def record(text: str, **options: Any) -> list[Chunk]:
        searched.append(text)
        return []

    monkeypatch.setattr("app.main.retrieve", record)
    mock_claude()
    client.post("/ask", json=QUESTION)
    roles = ["user", "assistant", "user", "assistant", "user"]
    messages = [{"role": role, "content": f"message {n}"} for n, role in enumerate(roles)]
    client.post("/ask/stream", json={"messages": messages})
    # A follow-up is searched together with the question before it.
    assert searched == [QUESTION["question"], "message 4\nmessage 2"]


def test_ask_passes_its_filters_to_the_search(
    client: TestClient, mock_claude: MockClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[SearchOptions] = []

    def record(text: str, options: SearchOptions) -> list[Chunk]:
        used.append(options)
        return []

    monkeypatch.setattr("app.main.retrieve", record)
    mock_claude()
    client.post("/ask", json=QUESTION)
    client.post("/ask", json=QUESTION | {"department": " finance", "include_superseded": True})
    assert used == [SearchOptions(), SearchOptions("Finance", include_superseded=True)]

    response = client.post("/ask", json=QUESTION | {"department": "Legal"})
    assert response.status_code == 404
    assert response.json()["detail"] == "Unknown department: Legal"


@pytest.mark.parametrize("found", ["nothing relevant", "nothing that fits the budget"])
def test_without_chunks_both_routes_decline_without_calling_claude(
    client: TestClient, mock_claude: MockClaude, monkeypatch: pytest.MonkeyPatch, found: str
) -> None:
    if found == "nothing relevant":
        monkeypatch.setattr("app.main.retrieve", lambda text, **options: [])
        sent = mock_claude()
    else:
        sent = mock_claude(context_token_budget=1)
    answer = client.post("/ask", json=QUESTION).json()
    assert answer == {"answer": ABSTAIN_ANSWER, "answered": False, "citations": []}
    events = read_events(client.post("/ask/stream", json=CHAT).text)
    assert events == [("text", {"text": ABSTAIN_ANSWER}), ("done", {})]
    assert sent == []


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
    assert [log["input_tokens"] for log in claude_calls(caplog)] == [1000]


def test_only_the_newest_turns_that_fit_are_kept() -> None:
    def turn(number: int) -> list[ChatMessage]:
        # 30 characters each, so 12 tokens a message and 24 a turn.
        return [
            ChatMessage(role="user", content=f"{number}" * 30),
            ChatMessage(role="assistant", content=f"{number}" * 30),
        ]

    history = turn(1) + turn(2) + turn(3)
    assert recent_turns(history, 72) == history
    assert recent_turns(history, 71) == turn(2) + turn(3)
    assert recent_turns(history, 23) == []
    # A long newest turn is not skipped in favour of an older one.
    long_turn = [ChatMessage(role="user", content="a" * 300)]
    assert recent_turns(turn(1) + long_turn, 50) == []
    # A reply without its question is dropped.
    assert recent_turns(turn(1)[1:] + turn(2), 100) == turn(2)


@pytest.mark.parametrize(("url", "body"), [("/ask", QUESTION), ("/ask/stream", CHAT)])
def test_a_request_over_the_limit_is_not_sent(
    client: TestClient, mock_claude: MockClaude, url: str, body: dict[str, Any]
) -> None:
    sent = mock_claude(max_input_tokens=300)
    response = client.post(url, json=body)
    assert response.status_code == 413
    assert "the limit is 300" in response.json()["detail"]
    assert sent == []


def test_anthropic_counts_the_tokens_exactly(mock_claude: MockClaude) -> None:
    count = httpx2.Response(200, json={"input_tokens": 301})
    sent = mock_claude(count, anthropic_base_url=None, max_input_tokens=300)
    with pytest.raises(llm.RequestTooLargeError, match="about 301 tokens"):
        llm.ask_claude("Be brief.", [llm.user_message("Hello")])
    assert "max_tokens" not in sent[0]


def test_a_failed_count_falls_back_to_the_estimate(mock_claude: MockClaude) -> None:
    sent = mock_claude(error_reply(404, "not_found_error"), answer_reply(), anthropic_base_url=None)
    llm.ask_claude("Be brief.", [llm.user_message("Hello")])
    assert len(sent) == 2


def test_the_estimate_is_not_lower_than_real_requests(mock_claude: MockClaude) -> None:
    # Real counts from Claude Haiku 5.5 on 2026-12-29.
    mock_claude()
    chunks = caching.load_sample_chunks(DocumentCatalogue.load(CATALOGUE_PATH))
    ask = build_prompt("answer_v4", chunks, "How many unused leave days can I carry over?")
    chat = build_prompt("chat_v1", chunks, "Which form do I use for that?")
    history = [
        llm.user_message("Can I carry over unused leave?"),
        llm.user_message("Yes, up to 8 days."),
    ]
    tools = [SUBMIT_ANSWER_TOOL]
    ask_tokens = llm.count_tokens("m", ask.system, [llm.user_message(ask.user)], tools)
    chat_tokens = llm.count_tokens("m", chat.system, [*history, llm.user_message(chat.user)])
    assert 1009 <= ask_tokens < 1009 * 1.5
    assert 541 <= chat_tokens < 541 * 1.5


def test_cached_tokens_are_requested_logged_and_priced(
    mock_claude: MockClaude, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app")
    cached = {"cache_creation_input_tokens": 400, "cache_read_input_tokens": 1000}
    sent = mock_claude(httpx2.Response(200, json=MESSAGE | {"usage": USAGE | cached}))
    llm.ask_claude("Be brief.", [llm.user_message("Hello")], cache_system=True)
    assert sent[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    log = claude_calls(caplog)[0]
    assert (log["cache_write_tokens"], log["cache_read_tokens"]) == (400, 1000)
    # $1 per million for 1000 + 400 x 1.25 + 1000 x 0.1 tokens, and $5 for 200.
    assert log["cost_usd"] == 0.0026


def test_caching_experiment_reads_the_cache_results(mock_claude: MockClaude) -> None:
    def reply(write: int, read: int) -> httpx2.Response:
        cached = {"cache_creation_input_tokens": write, "cache_read_input_tokens": read}
        return httpx2.Response(200, json=MESSAGE | {"usage": USAGE | cached})

    sent = mock_claude(reply(700, 0), reply(0, 700), reply(0, 0), reply(0, 0))
    results = caching.run_prompts()
    assert [result["cached"] for result in results] == [True, False]
    assert ["tools" in request for request in sent] == [True, True, False, False]
