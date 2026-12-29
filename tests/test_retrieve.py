import asyncio
from datetime import date
from pathlib import Path

import chromadb
import pytest
from test_index import CHUNKS, fake_embed

from app.llm import estimate_tokens
from app.models import Chunk
from app.prompt_loader import assemble_prompt, select_chunks
from app.rag import index, retrieve
from app.rag.index import index_chunks, open_collection


@pytest.fixture
def collection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> chromadb.Collection:
    monkeypatch.setattr(index, "embed", fake_embed)
    collection = open_collection(tmp_path)
    monkeypatch.setattr(retrieve, "get_collection", lambda: collection)
    return collection


def test_retrieve_returns_five_chunks_by_default(collection: chromadb.Collection) -> None:
    asyncio.run(index_chunks(collection, CHUNKS))
    results = retrieve.retrieve(CHUNKS[10].text)
    assert len(results) == 5
    assert results[0].chunk == CHUNKS[10]
    assert len(retrieve.retrieve("Hotel limits?", k=3)) == 3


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
    monkeypatch: pytest.MonkeyPatch, best: float, count: int
) -> None:
    results = [index.SearchResult(make_chunk(1, 5), best), index.SearchResult(make_chunk(2, 5), 0.1)]
    monkeypatch.setattr(retrieve, "retrieve", lambda question, k: results)
    assert len(retrieve.retrieve_relevant("How much leave?")) == count


def test_the_app_does_not_start_with_an_empty_index(collection: chromadb.Collection) -> None:
    with pytest.raises(retrieve.EmptyIndexError):
        retrieve.prepare_search()
