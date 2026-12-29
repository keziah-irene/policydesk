"""Store the policy chunks in Chroma and search them by meaning.

Run from the project root to build or update the index: python -m app.rag.index
The embedding model runs on this computer. It is downloaded once from Hugging Face.
"""

import asyncio
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import PROJECT_ROOT
from app.documents import DocumentCatalogue
from app.models import Chunk
from app.rag.chunk import CATALOGUE_PATH, chunk_catalogue

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

INDEX_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "policies"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Chunks embedded and saved together.
BATCH_SIZE = 32
# Requests are served in several threads, but the model is only safe to use in one at a time.
MODEL_LOCK = Lock()


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    # 1 means the same meaning, and about 0 means unrelated.
    similarity: float


@lru_cache
def get_model() -> "SentenceTransformer":
    # Imported here because it takes many seconds, and most commands do not need it.
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging

    logging.disable_progress_bar()
    try:
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu")  # downloads it


def embed(texts: list[str], allow_long: bool = False) -> list[list[float]]:
    """Turn each text into a vector that represents its meaning.

    The model ignores the end of a long text, so that is an error unless allow_long is set.
    """
    with MODEL_LOCK:
        model = get_model()
        limit = model.get_max_seq_length()
        for text in texts:
            if allow_long or not limit:
                break
            if len(model.tokenizer(text, verbose=False)["input_ids"]) > limit:
                raise ValueError(f"text is too long for the embedding model: {text[:60]!r}")
        vectors: list[list[float]] = model.encode(texts, normalize_embeddings=True).tolist()
    return vectors


def open_collection(path: Path = INDEX_PATH) -> chromadb.Collection:
    """Open the index, creating an empty one if there is none."""
    client = chromadb.PersistentClient(path, ChromaSettings(anonymized_telemetry=False))
    return client.get_or_create_collection(
        COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
        metadata={"embedding_model": EMBEDDING_MODEL},
    )


async def index_chunks(collection: chromadb.Collection, chunks: list[Chunk]) -> None:
    """Make the index hold exactly these chunks.

    Chunks are saved by ID, so running this again replaces them instead of adding copies.
    """
    if not chunks:
        raise ValueError("there are no chunks to index")
    # One batch at a time, because the model already uses several processor cores.
    for start in range(0, len(chunks), BATCH_SIZE):
        await asyncio.to_thread(save_batch, collection, chunks[start : start + BATCH_SIZE])
    old = set(collection.get(include=[])["ids"]) - {chunk.chunk_id for chunk in chunks}
    if old:
        collection.delete(ids=sorted(old))


async def ingest(collection: chromadb.Collection, catalogue: DocumentCatalogue) -> None:
    """Index every policy. All are parsed first, so an unreadable file changes nothing."""
    await index_chunks(collection, await chunk_catalogue(catalogue))


def save_batch(collection: chromadb.Collection, chunks: list[Chunk]) -> None:
    collection.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        embeddings=embed([chunk.text for chunk in chunks]),  # type: ignore[arg-type]
        documents=[chunk.text for chunk in chunks],
        metadatas=[to_metadata(chunk) for chunk in chunks],
    )


def search(
    collection: chromadb.Collection, query: str, k: int = 5, where: dict[str, Any] | None = None
) -> list[SearchResult]:
    """Return the k chunks closest in meaning to the query, best first.

    where limits the search to chunks with matching details, such as {"status": "current"}.
    """
    found = collection.query(
        # A long question can still be searched by its first 200 words or so.
        query_embeddings=embed([query], allow_long=True),  # type: ignore[arg-type]
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    assert found["documents"] and found["metadatas"] and found["distances"]
    return [
        SearchResult(to_chunk(chunk_id, text, dict(metadata)), similarity=1 - distance)
        for chunk_id, text, metadata, distance in zip(
            found["ids"][0],
            found["documents"][0],
            found["metadatas"][0],
            found["distances"][0],
            strict=True,
        )
    ]


def get_chunks(
    collection: chromadb.Collection, where: dict[str, Any] | None = None
) -> list[Chunk]:
    """Return every chunk with matching details."""
    found = collection.get(where=where, include=["documents", "metadatas"])
    assert found["documents"] is not None and found["metadatas"] is not None
    return [
        to_chunk(chunk_id, text, dict(metadata))
        for chunk_id, text, metadata in zip(
            found["ids"], found["documents"], found["metadatas"], strict=True
        )
    ]


def to_metadata(chunk: Chunk) -> dict[str, Any]:
    """Return a chunk's details in a form Chroma can store and filter."""
    details = asdict(chunk) | {"effective_date": chunk.effective_date.isoformat()}
    del details["chunk_id"], details["text"]
    return details


def to_chunk(chunk_id: str, text: str, metadata: dict[str, Any]) -> Chunk:
    details: dict[str, Any] = metadata | {
        "effective_date": date.fromisoformat(metadata["effective_date"])
    }
    return Chunk(chunk_id=chunk_id, text=text, **details)


def main() -> None:
    collection = open_collection()
    before = collection.count()
    asyncio.run(ingest(collection, DocumentCatalogue.load(CATALOGUE_PATH)))
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    documents = len({metadata["doc_id"] for metadata in metadatas})
    print(f"Chunks before: {before}, after: {collection.count()}, from {documents} documents")


if __name__ == "__main__":
    main()
