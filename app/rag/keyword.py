"""Search by exact words with BM25, and merge the result with the search by meaning."""

import re

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from app.models import Chunk

# The usual value. It stops a first place in one list from outweighing everything else.
RRF_CONSTANT = 60


def split_terms(text: str) -> list[str]:
    """Split text into lower-case words, keeping codes such as hr-205 whole."""
    return re.findall(r"\w+(?:-\w+)*", text.lower())


def keyword_search(chunks: list[Chunk], query: str, k: int) -> list[Chunk]:
    """Return up to k chunks that share words with the query, best first."""
    if not chunks:
        return []
    texts = [split_terms(chunk.text) for chunk in chunks]
    terms = split_terms(query)
    scores = BM25Okapi(texts).get_scores(terms)
    matches = [
        (score, chunk)
        for score, chunk, words in zip(scores, chunks, texts, strict=True)
        if not set(terms).isdisjoint(words)
    ]
    matches.sort(key=lambda match: match[0], reverse=True)
    return [chunk for _, chunk in matches[:k]]


def merge_ranks(*rankings: list[Chunk]) -> list[Chunk]:
    """Merge ranked lists with reciprocal rank fusion, best first.

    Only positions are used, because the scores of the two searches cannot be compared.
    """
    chunks: dict[str, Chunk] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            chunks[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0) + 1 / (RRF_CONSTANT + rank)
    return [chunks[chunk_id] for chunk_id in sorted(scores, key=lambda i: scores[i], reverse=True)]
