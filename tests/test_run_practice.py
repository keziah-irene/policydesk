import json
from pathlib import Path
from typing import Any

import pytest

from eval import common, run_practice
from eval.golden import load_golden
from eval.run_practice import classify, find_problems

PASS = {
    "answerable": True, "source_chunk_ids": ["a", "b"], "retrieved": ["b", "x", "a"],
    "answered": True, "error": None, "judge": {"faithful": True, "relevant": True},
}
UNCOVERED = PASS | {"answerable": False, "source_chunk_ids": [], "answered": False, "judge": None}


@pytest.mark.parametrize(
    ("record", "cause", "problem"),
    [
        (PASS, None, ""),
        (UNCOVERED, None, ""),
        # A judge can pass an answer that is missing a part, so a missing chunk always counts.
        (PASS | {"retrieved": ["a"]}, "retrieval", "not found: b"),
        (PASS | {"retrieved": ["a"], "answered": False}, "retrieval", "declined"),
        (PASS | {"answered": False}, "generation", "declined"),
        (PASS | {"answered": None, "error": "cut off"}, "generation", "cut off"),
        (PASS | {"judge": {"faithful": False, "relevant": True}}, "generation", "not faithful"),
        (PASS | {"judge": {"faithful": True, "relevant": False}}, "generation", "not relevant"),
        (UNCOVERED | {"answered": True, "judge": PASS["judge"]}, "generation", "no policy covers"),
    ],
)
def test_failures_are_classified(record: dict[str, Any], cause: str | None, problem: str) -> None:
    assert classify(record) == cause
    assert problem in "; ".join(find_problems(record))
    assert bool(find_problems(record)) == bool(cause)


def test_the_command_saves_both_runs_and_can_show_them_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def answer(question: Any, catalogue: object, k: int) -> dict[str, Any]:
        found = question.source_chunk_ids if k == 12 else []
        base = {"id": question.id, "question": question.question, "answer": "Yes.", "cited": found}
        return PASS | base | {
            "expected_answer": question.expected_answer, "answerable": question.answerable,
            "source_chunk_ids": question.source_chunk_ids, "retrieved": found,
            "answered": question.answerable,
        }

    judged: list[str] = []

    def judge(item: dict[str, Any], *args: object) -> dict[str, Any]:
        judged.append(item["id"])
        return item | {"judge": PASS["judge"]}

    class Settings:
        claude_model = "test-model"

    monkeypatch.setattr(common, "RESULTS_FOLDER", tmp_path)
    monkeypatch.setattr(run_practice, "answer_one", answer)
    monkeypatch.setattr(run_practice, "judge_item", judge)
    monkeypatch.setattr(run_practice, "get_settings", Settings)
    for name in ("get_client", "prepare_search", "load_chunks"):
        monkeypatch.setattr(run_practice, name, lambda: None)
    monkeypatch.setattr("sys.argv", ["run_practice"])
    run_practice.main()
    saved = json.loads((tmp_path / "practice.json").read_text("utf-8"))
    assert saved["summary"] == {
        "5": {"questions": 20, "passed": 4, "retrieval": 16, "generation": 0},
        "12": {"questions": 20, "passed": 20, "retrieval": 0, "generation": 0},
    }
    assert len(judged) == 2 * sum(item.answerable for item in load_golden("practice"))

    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["run_practice", "--show"])
    run_practice.main()
    assert "P01 with 5 chunks: retrieval" in capsys.readouterr().out
    assert len(judged) == 32
