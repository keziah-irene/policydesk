import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx2
import pytest
from anthropic import APIConnectionError, DefaultHttpxClient

from app import llm
from eval import common, compare_models, unsupplied_policy, variation

REPLY = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "test-model",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "x"},
        {"type": "text", "text": "24 days. "},
        {"type": "text", "text": "Use form HR-204."},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 5},
}
Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Use dummy settings, and forget any settings or client cached by another test."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-value")
    monkeypatch.setenv("CLAUDE_MODEL", "test-model")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://claude.example/api")
    # Keep the real functions, because some tests replace them.
    cached = [llm.get_settings, llm.get_client]
    for function in cached:
        function.cache_clear()
    yield
    for function in cached:
        function.cache_clear()


def use_mock(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> None:
    """Send the real client's requests to a handler instead of the network."""
    client = llm.get_client().with_options(
        http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handler)), max_retries=0
    )
    monkeypatch.setattr(llm, "get_client", lambda: client)


def test_ask_claude_sends_the_model_system_prompt_and_text_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=REPLY)

    use_mock(monkeypatch, handler)
    message = llm.ask_claude("Be brief.", [llm.user_message("How many days?")])

    assert llm.reply_text(message) == "24 days. Use form HR-204."
    assert str(requests[0].url) == "https://claude.example/api/v1/messages"
    assert requests[0].headers["authorization"] == "Bearer dummy-value"
    body = json.loads(requests[0].content)
    assert body["model"] == "test-model"
    assert body["system"] == [{"type": "text", "text": "Be brief."}]
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "How many days?"}]}
    ]


def test_anthropic_is_used_when_no_base_url_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = llm.get_settings().model_copy(update={"anthropic_base_url": None})
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    client = llm.get_client()
    assert client.base_url.host == "api.anthropic.com"
    assert client.api_key == "dummy-value"


def test_real_claude_requests_are_blocked() -> None:
    # The SDK reports the blocked request as a connection error.
    with pytest.raises(APIConnectionError) as error:
        llm.ask_claude("Be brief.", [llm.user_message("How many days?")])
    assert "Mock it instead" in str(error.value.__cause__)


def test_variation_counts_different_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        extra = " Enjoy!" if calls == 1 else ""
        text = {"type": "text", "text": f"24 days, form HR-204.{extra}"}
        return httpx2.Response(200, json=REPLY | {"content": [text]})

    use_mock(monkeypatch, handler)
    result = variation.run_setting("Policy", None)
    assert calls == 5
    assert result["different_answers"] == 2


def test_variation_records_a_rejected_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert json.loads(request.content)["temperature"] == 0.2
        error = {"type": "invalid_request_error", "message": "temperature not supported"}
        return httpx2.Response(400, json={"type": "error", "error": error})

    use_mock(monkeypatch, handler)
    result = variation.run_setting("Policy", {"temperature": 0.2})
    assert result["accepted"] is False


def test_unsupplied_policy_asks_with_and_without_the_leave_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        prompts.append(json.loads(request.content)["system"][0]["text"])
        return httpx2.Response(200, json=REPLY)

    use_mock(monkeypatch, handler)
    results = unsupplied_policy.run_prompts()
    assert [result["prompt"] for result in results] == ["no policy", "leave policy only"]
    assert ["HR-204" in prompt for prompt in prompts] == [False] * 3 + [True] * 3


def test_compare_models_asks_both_models_and_summarises_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        good = json.loads(request.content)["model"] == "good"
        text = "12, 24, 3, 8, HR-205, 15 December, parental leave" if good else "Unsure"
        return httpx2.Response(200, json=REPLY | {"content": [{"type": "text", "text": text}]})

    use_mock(monkeypatch, handler)
    answers = list(compare_models.compare(["good", "weak"]))
    summary = compare_models.summarise(["good", "weak"], answers)
    assert len(answers) == 10
    assert [row["facts_found"] for row in summary] == ["5 of 5", "0 of 5"]
    assert summary[0]["average_output_tokens"] == 5


def test_compare_models_keeps_answers_saved_before_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        assert json.loads(request.content)["max_tokens"] == 1500
        if calls == 4:
            error = {"type": "billing_error", "message": "more credits needed"}
            return httpx2.Response(402, json={"type": "error", "error": error})
        return httpx2.Response(200, json=REPLY)

    monkeypatch.setenv("CLAUDE_CAPABLE_MODEL", "capable-model")
    monkeypatch.setattr(common, "RESULTS_FOLDER", tmp_path)
    use_mock(monkeypatch, handler)
    with pytest.raises(SystemExit, match="after 3 saved answers"):
        compare_models.main()
    saved = json.loads((tmp_path / "compare_models.json").read_text(encoding="utf-8"))
    assert len(saved["answers"]) == 3
