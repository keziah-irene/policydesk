import json
from pathlib import Path
from typing import Any

import pytest

from eval import common, run_final
from eval.golden import GoldenQuestion, load_golden

GOOD = {"faithful": True, "relevant": True}
HELD_OUT = load_golden("held_out")


def make_record(question: GoldenQuestion, **changes: Any) -> dict[str, Any]:
    return {
        "id": question.id, "question": question.question, "answerable": question.answerable,
        "expected_answer": question.expected_answer, "answer": "Yes.", "error": None,
        "source_chunk_ids": question.source_chunk_ids, "retrieved": question.source_chunk_ids,
        "answered": question.answerable, "judge": GOOD if question.answerable else None,
        "problems": [], "cause": None,
    } | changes


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Saved tuning results and mocked answers. Records the questions that were asked."""
    monkeypatch.setattr(common, "RESULTS_FOLDER", tmp_path)
    tuning = [make_record(question) for question in load_golden()]
    verdicts = [
        {"golden_id": r["id"], "answer": r["answer"], "judge": GOOD} for r in tuning if r["answered"]
    ]
    common.save_results("answers.json", {"answers": tuning})
    common.save_results("judge_answers.json", {"results": verdicts})
    common.save_results("judge_agreement.json", {"summary": {"agreed": 9}})
    questions: list[str] = []

    def run_one(question: GoldenQuestion, k: int, *args: object) -> dict[str, Any]:
        assert k == 12
        questions.append(question.id)
        return make_record(question)

    class Settings:
        claude_model = "test-model"
        search_results = 12

    monkeypatch.setattr(run_final, "run_one", run_one)
    monkeypatch.setattr(run_final, "get_settings", Settings)
    monkeypatch.setattr(run_final, "CALLS_AT_ONCE", 1)
    for name in ("get_client", "prepare_search", "load_chunks"):
        monkeypatch.setattr(run_final, name, lambda: None)
    monkeypatch.setattr("sys.argv", ["run_final"])
    return questions


def test_every_target_is_reported_and_the_run_cannot_be_repeated(
    asked: list[str], tmp_path: Path
) -> None:
    run_final.main()
    assert asked == [question.id for question in HELD_OUT]
    saved = json.loads((tmp_path / "final.json").read_text("utf-8"))
    assert [(row["result"], row["met"]) for row in saved["report"]] == [
        (1.0, True), ("8 of 8", True), ("6 of 6", True), ("9 of 15", False),
    ]
    with pytest.raises(SystemExit, match="already done"):
        run_final.main()
    assert len(asked) == 10


def test_a_stopped_run_carries_on_without_asking_again(
    asked: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_one = run_final.run_one

    def stop_at_the_fourth(*args: Any) -> dict[str, Any]:
        if len(asked) == 3:
            raise ValueError("no credit")
        return run_one(*args)

    monkeypatch.setattr(run_final, "run_one", stop_at_the_fourth)
    with pytest.raises(SystemExit, match="Error after 3 saved answers: no credit"):
        run_final.main()
    monkeypatch.setattr(run_final, "run_one", run_one)
    run_final.main()
    assert asked == [question.id for question in HELD_OUT]
    assert json.loads((tmp_path / "final.json").read_text("utf-8"))["complete"]


def test_misses_lower_the_scores() -> None:
    records = [make_record(question) for question in HELD_OUT]
    records[0] |= {"retrieved": ["a", "b", "c", "d", "e", *records[0]["source_chunk_ids"]]}
    records[1] |= {"answered": False, "judge": None}
    records[2] |= {"judge": GOOD | {"faithful": False}}
    records[-1] |= {"answered": True, "judge": GOOD}
    assert run_final.score_split(records) == {
        "recall_at_5": 0.875, "faithful": 6, "covered": 8, "declined": 1, "uncovered": 2,
    }


def test_scores_for_other_answers_are_refused(asked: list[str]) -> None:
    common.save_results("judge_answers.json", {"results": []})
    with pytest.raises(SystemExit, match="do not match"):
        run_final.main()
    assert asked == []
