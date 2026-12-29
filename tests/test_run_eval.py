import json
from pathlib import Path

import pytest
from test_index import CHUNKS

from app.models import Chunk
from app.rag.retrieve import SearchOptions
from app.rag.reword import Reworded
from eval import common, run_eval
from eval.golden import GoldenQuestion
from eval.run_eval import evaluate, score


@pytest.mark.parametrize(
    ("found", "k", "expected"),
    [
        # hit rate, recall, precision, MRR for the sources "a" and "b"
        (["a", "b", "x"], 3, [1, 1, 2 / 3, 1]),
        (["x", "b", "y", "a"], 3, [1, 0.5, 1 / 3, 0.5]),
        (["x", "b", "y", "a"], 4, [1, 1, 0.5, 0.5]),
        (["x", "y", "z", "a"], 3, [0, 0, 0, 0]),
    ],
)
def test_one_question_is_scored(found: list[str], k: int, expected: list[float]) -> None:
    result = score(found, ["a", "b"], k)
    assert list(result) == ["hit_rate", "recall", "precision", "mrr"]
    assert list(result.values()) == pytest.approx(expected)


def make_question(number: int, sources: list[str]) -> GoldenQuestion:
    return GoldenQuestion(
        id=f"G{number}", split="tune", type="direct", question=f"Question {number}",
        expected_answer="Yes.", source_chunk_ids=sources,
    )


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Always find the first ten chunks, and record each question searched."""
    searched: list[str] = []

    def retrieve(question: str, k: int = 5, options: SearchOptions | None = None, queries: list[str] | None = None) -> list[Chunk]:
        searched.extend(queries or [question])
        return CHUNKS[:k]

    monkeypatch.setattr(run_eval, "retrieve", retrieve)
    return searched


def test_only_answerable_questions_are_averaged(fake_search: list[str]) -> None:
    fourth, missing = CHUNKS[3].chunk_id, CHUNKS[50].chunk_id
    questions = [make_question(1, [fourth]), make_question(2, [missing]), make_question(3, [])]
    results = evaluate(questions, SearchOptions())
    assert fake_search == ["Question 1", "Question 2"]
    assert [results["metrics"][k]["recall"] for k in ("3", "5", "10")] == [0, 0.5, 0.5]
    assert results["metrics"]["5"] == {
        "hit_rate": 0.5, "recall": 0.5, "precision": 0.1, "mrr": 0.125,
    }
    assert [item["source_ranks"] for item in results["questions"]] == [{fourth: 4}, {missing: None}]


def test_reworded_questions_are_searched_and_priced(
    fake_search: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [
        Reworded(["Annual leave"], failed=False, cost_usd=0.001),
        Reworded(["Question 2"], failed=True, cost_usd=0.003),
    ]
    monkeypatch.setattr(run_eval, "reword", lambda question, style: replies.pop(0))
    questions = [make_question(number, [CHUNKS[0].chunk_id]) for number in (1, 2)]
    results = evaluate(questions, SearchOptions(), "rewrite")
    assert fake_search == ["Annual leave", "Question 2"]
    assert results["average_claude_cost_usd"] == 0.002
    assert results["unusable_rewordings"] == 1
    assert results["questions"][0]["queries"] == ["Annual leave"]


def test_the_command_saves_the_baseline_without_the_held_out_questions(
    fake_search: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(run_eval, "prepare_search", lambda options: None)
    monkeypatch.setattr(run_eval, "get_collection", lambda: type("C", (), {"count": lambda self: 88})())
    monkeypatch.setattr(common, "RESULTS_FOLDER", tmp_path)
    monkeypatch.setattr("sys.argv", ["run_eval"])
    run_eval.main()
    saved = json.loads((tmp_path / "baseline.json").read_text("utf-8"))
    assert saved["configuration"]["split"] == "tune"
    assert saved["configuration"]["options"]["include_superseded"]
    assert saved["questions_with_superseded_in_top_5"] == 16
    assert [item["id"] for item in saved["questions"]] == [f"G{n:02}" for n in range(1, 17)]
