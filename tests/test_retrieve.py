import asyncio
from datetime import date
from pathlib import Path
from typing import Any

import chromadb
import pytest
from test_index import CHUNKS, fake_embed

from app.llm import estimate_tokens
from app.models import Chunk
from app.prompt_loader import assemble_prompt, select_chunks
from app.rag import index, retrieve
from app.rag.index import index_chunks, open_collection
from app.rag.keyword import keyword_search, merge_ranks
from app.rag.retrieve import SearchOptions


@pytest.fixture
def collection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> chromadb.Collection:
    monkeypatch.setattr(index, "embed", fake_embed)
    collection = open_collection(tmp_path)
    monkeypatch.setattr(retrieve, "get_collection", lambda: collection)
    return collection


def test_retrieve_returns_twelve_chunks_by_default(collection: chromadb.Collection) -> None:
    asyncio.run(index_chunks(collection, CHUNKS))
    chunks = retrieve.retrieve(CHUNKS[10].text)
    assert len(chunks) == 12
    assert chunks[0] == CHUNKS[10]
    assert len(retrieve.retrieve(CHUNKS[10].text, k=3)) == 3


def test_an_empty_index_is_reported(collection: chromadb.Collection) -> None:
    with pytest.raises(retrieve.EmptyIndexError, match="python -m app.rag.index"):
        retrieve.retrieve("How much leave?")


def make_chunk(number: int, words: int) -> Chunk:
    text = "leave " * words
    return Chunk(f"leave-{number}", "DOC-002", "Leave", text, "HR", "current", date(2026, 1, 1))


def test_chunks_are_labelled_and_kept_in_rank_order() -> None:
    chunks = [make_chunk(2, 5), make_chunk(1, 5)]
    prompt, used = assemble_prompt("answer_v4", "How much leave?", chunks, 1000)
    assert used == chunks
    assert 0 < prompt.user.index('<chunk id="leave-2">') < prompt.user.index('<chunk id="leave-1">')


def test_chunks_stop_at_the_first_that_does_not_fit() -> None:
    # The last chunk would fit, but skipping ahead would break the rank order.
    chunks = [make_chunk(1, 20), make_chunk(2, 200), make_chunk(3, 1)]
    prompt, used = assemble_prompt("answer_v4", "How much leave?", chunks, 100)
    assert used == chunks[:1]
    assert "leave-2" not in prompt.user and "leave-3" not in prompt.user


def test_the_budget_is_exact_and_counts_the_labels() -> None:
    chunk = make_chunk(1, 20)
    size = estimate_tokens(f'<chunk id="leave-1">\n{chunk.text.strip()}\n</chunk>')
    assert select_chunks([chunk], size) == [chunk]
    assert select_chunks([chunk], size - 1) == []


@pytest.mark.parametrize(("best", "count"), [(0.2, 2), (0.19, 0)])
def test_a_low_best_score_means_nothing_is_relevant(
    collection: chromadb.Collection, monkeypatch: pytest.MonkeyPatch, best: float, count: int
) -> None:
    asyncio.run(index_chunks(collection, CHUNKS[:1]))
    results = [index.SearchResult(make_chunk(1, 5), best), index.SearchResult(make_chunk(2, 5), 0.1)]
    monkeypatch.setattr(retrieve, "search", lambda *args: results)
    assert len(retrieve.retrieve("How much leave?")) == count


@pytest.mark.parametrize("keyword", [False, True])
def test_filters_apply_to_every_kind_of_search(
    collection: chromadb.Collection, keyword: bool
) -> None:
    asyncio.run(index_chunks(collection, CHUNKS))
    question = "How many days of annual leave do I get?"

    def found(**options: Any) -> list[Chunk]:
        return retrieve.retrieve(question, 88, SearchOptions(keyword=keyword, **options))

    assert {chunk.status for chunk in found()} == {"current"}
    assert {chunk.status for chunk in found(include_superseded=True)} == {"current", "superseded"}
    finance = found(department="Finance")
    assert {chunk.department for chunk in finance} == {"Finance"}
    human_resources = found(department="Human Resources")
    assert {chunk.status for chunk in human_resources} == {"current"}


def test_keyword_search_finds_an_exact_code() -> None:
    current = [chunk for chunk in CHUNKS if chunk.status == "current"]
    assert [c.chunk_id for c in keyword_search(current, "hr-205", 5)] == ["leave-2026-004"]
    assert keyword_search(current, "zebra", 5) == []
    assert keyword_search([], "leave", 5) == []


def test_merging_prefers_chunks_that_both_searches_found() -> None:
    a, b, c, d = (make_chunk(number, 1) for number in range(4))
    # b is second in both lists, which beats first place in only one.
    assert merge_ranks([a, b], [c, b, d]) == [b, a, c, d]
    assert merge_ranks([a, b], []) == [a, b]


def test_reranking_reorders_twenty_candidates(
    collection: chromadb.Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(index_chunks(collection, CHUNKS))
    question = "How many days of annual leave do I get?"
    candidates = retrieve.retrieve(question, 20)

    def score(asked: str, texts: list[str]) -> list[float]:
        assert asked == question
        assert texts == [chunk.text for chunk in candidates]
        return [float(rank) for rank in range(20)]  # the last candidate is best

    monkeypatch.setattr("app.rag.rerank.score_pairs", score)
    chunks = retrieve.retrieve(question, options=SearchOptions(rerank=True))
    assert chunks == candidates[::-1][:12]


def test_the_app_does_not_start_with_an_empty_index(collection: chromadb.Collection) -> None:
    with pytest.raises(retrieve.EmptyIndexError):
        retrieve.prepare_search()


def test_several_queries_are_searched_and_merged(collection: chromadb.Collection) -> None:
    asyncio.run(index_chunks(collection, CHUNKS))
    leave, travel = CHUNKS[10], next(c for c in CHUNKS if c.chunk_id == "travel-005")
    # The question itself matches nothing, so the results come from the queries.
    chunks = retrieve.retrieve("zebra", 40, queries=[leave.text, travel.text])
    assert leave in chunks and travel in chunks
    assert retrieve.retrieve("zebra") == []
