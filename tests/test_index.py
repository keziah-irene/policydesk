import hashlib
import re
from pathlib import Path

import chromadb
import pytest

from app.documents import DocumentCatalogue
from app.rag import index
from app.rag.chunk import CATALOGUE_PATH, chunk_catalogue
from app.rag.index import index_chunks, open_collection, search

CHUNKS = chunk_catalogue(DocumentCatalogue.load(CATALOGUE_PATH))


def fake_embed(texts: list[str], allow_long: bool = False) -> list[list[float]]:
    """Compare texts by shared words, so tests do not need the real model."""
    vectors = []
    for text in texts:
        vector = [0.0] * 512
        for word in re.findall(r"[\w-]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
        vectors.append(vector)
    return vectors


@pytest.fixture
def collection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> chromadb.Collection:
    monkeypatch.setattr(index, "embed", fake_embed)
    return open_collection(tmp_path)


def test_indexing_twice_creates_no_duplicates(collection: chromadb.Collection) -> None:
    index_chunks(collection, CHUNKS)
    index_chunks(collection, CHUNKS)
    assert collection.count() == len(CHUNKS) == 88
    metadatas = collection.get()["metadatas"] or []
    assert len({metadata["doc_id"] for metadata in metadatas}) == 12


def test_changed_and_removed_chunks_are_updated(collection: chromadb.Collection) -> None:
    index_chunks(collection, CHUNKS)
    changed = [*CHUNKS[:2]]
    changed[0] = index.to_chunk(CHUNKS[0].chunk_id, "New text", index.to_metadata(CHUNKS[0]))
    index_chunks(collection, changed)
    assert collection.get()["documents"] == ["New text", CHUNKS[1].text]


def test_an_empty_list_does_not_clear_the_index(collection: chromadb.Collection) -> None:
    index_chunks(collection, CHUNKS[:1])
    with pytest.raises(ValueError, match="no chunks"):
        index_chunks(collection, [])
    assert collection.count() == 1


def test_search_returns_whole_chunks_best_first(collection: chromadb.Collection) -> None:
    index_chunks(collection, CHUNKS)
    wanted = next(chunk for chunk in CHUNKS if chunk.chunk_id == "travel-005")
    results = search(collection, wanted.text, k=3)
    assert results[0].chunk == wanted
    assert results[0].similarity == pytest.approx(1, abs=0.001)
    similarities = [result.similarity for result in results]
    assert len(results) == 3 and similarities == sorted(similarities, reverse=True)
