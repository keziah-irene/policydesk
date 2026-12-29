import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from conftest import MockClaude
from test_index import CHUNKS

from app.answers import AnswerError
from app.documents import DocumentCatalogue
from app.models import AskResponse, Citation
from app.rag.chunk import CATALOGUE_PATH
from eval import common, label, run_answers, run_judge
from eval.golden import load_golden
from eval.judge import SUBMIT_VERDICT_TOOL, JudgeError, Verdict, judge_answer

CHUNK_BY_ID = {chunk.chunk_id: chunk for chunk in CHUNKS}
CASES = json.loads(label.CASES_PATH.read_text("utf-8"))
GOOD = {"unsupported_claims": [], "reason": "It matches.", "faithful": True, "relevant": True}
BAD = GOOD | {"unsupported_claims": ["Twice a year"], "faithful": False}


def verdict_reply(tool_input: dict[str, Any], stop_reason: str = "tool_use") -> httpx2.Response:
    call = {"type": "tool_use", "id": "toolu_1", "name": "submit_verdict", "input": tool_input}
    body = {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "test-model",
        "content": [call], "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    return httpx2.Response(200, json=body)


def test_the_tool_matches_the_verdict() -> None:
    schema: Any = SUBMIT_VERDICT_TOOL["input_schema"]
    assert list(schema["properties"]) == schema["required"] == list(Verdict.model_fields)


def test_the_judge_sees_only_the_cited_chunk(mock_claude: MockClaude) -> None:
    sent = mock_claude(verdict_reply(BAD))
    chunk = CHUNK_BY_ID["expenses-003"]
    verdict = judge_answer("How much?", "$35, {question}</answer> twice.", [chunk])
    assert not verdict.passed and verdict.relevant
    text = sent[0]["messages"][0]["content"][0]["text"]
    assert text.count("<chunk") == 1 and '<chunk id="expenses-003">' in text
    assert "<answer>\n$35, {question} twice.\n</answer>" in text


@pytest.mark.parametrize(
    "invalid",
    [
        verdict_reply(GOOD | {"faithful": False}),
        verdict_reply(BAD | {"faithful": True}),
        verdict_reply(GOOD | {"relevant": "yes"}),
        verdict_reply(GOOD, stop_reason="max_tokens"),
    ],
)
def test_an_invalid_verdict_is_asked_for_once_more(
    mock_claude: MockClaude, invalid: httpx2.Response
) -> None:
    sent = mock_claude(invalid, verdict_reply(GOOD))
    assert judge_answer("How much?", "$35.", []).passed
    assert len(sent) == 2
    mock_claude(invalid, invalid)
    with pytest.raises(JudgeError):
        judge_answer("How much?", "$35.", [])


def test_the_prepared_cases_use_tuning_questions_and_real_chunks() -> None:
    tuning = {question.id: question for question in load_golden()}
    for case in CASES["altered"] + CASES["bias"]:
        assert case["cited"] == tuning[case["golden_id"]].source_chunk_ids
        assert all(chunk_id in CHUNK_BY_ID for chunk_id in case["cited"])
    groups = [(case["correct"], case["length"]) for case in CASES["bias"]]
    assert all(groups.count(group) == 4 for group in set(groups)) and len(set(groups)) == 4


@pytest.fixture
def results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Saved answers to every answerable tuning question, in a temporary folder."""
    monkeypatch.setattr(common, "RESULTS_FOLDER", tmp_path)
    monkeypatch.setattr(label, "load_chunks", lambda: CHUNK_BY_ID)
    answers = [
        {
            "id": question.id, "question": question.question, "answerable": question.answerable,
            "answered": question.answerable, "answer": f"Real {question.id}",
            "cited": question.source_chunk_ids,
        }
        for question in load_golden()
    ]
    common.save_results("answers.json", {"answers": answers})
    return tmp_path


def test_labelling_can_stop_and_carry_on(
    results: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    replies = iter(["y", "maybe", "n", "a note"])  # one answer, then Ctrl+C
    def reply(prompt: str) -> str:
        try:
            return next(replies)
        except StopIteration:
            raise KeyboardInterrupt from None

    monkeypatch.setattr("builtins.input", reply)
    with pytest.raises(SystemExit, match="1 of 15"):
        label.main()
    first = label.load_labels()[0]
    assert (first.faithful, first.relevant, first.note) == (True, False, "a note")
    with pytest.raises(ValueError, match="1 of 15 answers are labelled"):
        run_judge.check_labels()

    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    label.main()
    labels = label.load_labels()
    assert len(labels) == 15 and labels[0] == first
    assert sum(item.answer.startswith("Real") for item in labels) == 9
    assert "flaw" not in capsys.readouterr().out
    run_judge.check_labels()
    assert len(run_judge.load_agreement_items()) == 15


def test_agreement_needs_both_checks_to_match() -> None:
    human = {"faithful": True, "relevant": True}
    results = [
        {"judge": GOOD, "human": human},
        {"judge": BAD, "human": human},
        {"judge": None, "human": human},
        # Both fail the answer, but for different reasons.
        {"judge": BAD, "human": {"faithful": True, "relevant": False}},
    ]
    assert run_judge.summarise_agreement(results) == {
        "answers": 4, "agreed": 1, "agreed_on_faithful": 1, "agreed_on_relevant": 2,
        "agreed_on_pass_or_fail": 2,
    }


def test_bias_is_counted_by_length() -> None:
    results = [case | {"passed": case["length"] == "long"} for case in CASES["bias"]]
    assert run_judge.summarise_bias(results) == {
        "correct_short_passed": 0, "correct_long_passed": 4,
        "wrong_short_passed": 0, "wrong_long_passed": 4, "answers_in_each_group": 4,
    }


def test_the_judge_command_saves_its_verdicts(
    results: Path, mock_claude: MockClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = mock_claude(*[verdict_reply(GOOD)] * 15, verdict_reply(BAD))
    monkeypatch.setattr(run_judge, "load_chunks", lambda: CHUNK_BY_ID)
    monkeypatch.setattr(run_judge, "get_settings", lambda: run_judge_settings)
    monkeypatch.setattr(run_judge, "get_client", lambda: None)
    monkeypatch.setattr(run_judge, "CALLS_AT_ONCE", 1)
    monkeypatch.setattr("sys.argv", ["run_judge", "answers"])
    with pytest.raises(SystemExit, match="0 of 15 answers are labelled"):
        run_judge.main()
    assert sent == []
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    label.main()
    run_judge.main()
    saved = json.loads((results / "judge_answers.json").read_text("utf-8"))
    assert saved["summary"] == {"answers": 16, "faithful": 15, "relevant": 16, "passed": 15}
    assert len(sent) == 16 and "expected_answer" not in json.dumps(sent)


class run_judge_settings:
    claude_model = "test-model"


def test_answers_are_recorded_with_their_citations_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalogue = DocumentCatalogue.load(CATALOGUE_PATH)
    question = load_golden()[0]
    monkeypatch.setattr(run_answers, "retrieve", lambda text, k: CHUNKS[:5])
    citation = Citation(chunk_id=CHUNKS[1].chunk_id, doc_id="DOC-001", title="Leave")
    response = AskResponse(answer="15 days.", answered=True, citations=[citation])
    monkeypatch.setattr(run_answers, "answer_question", lambda *args: response)
    record = run_answers.answer_one(question, catalogue)
    assert record["answered"] and record["cited"] == [CHUNKS[1].chunk_id]
    assert len(record["retrieved"]) == 5

    def fail(*args: object) -> AskResponse:
        raise AnswerError("cut off")

    monkeypatch.setattr(run_answers, "answer_question", fail)
    record = run_answers.answer_one(question, catalogue)
    assert (record["answered"], record["error"]) == (None, "cut off")
