"""Find the policy chunks that best match a question.

To see them for one question (free): python -m app.rag.retrieve "How much annual leave do I get?"
"""

import logging
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import chromadb

from app.config import ConfigError
from app.llm import get_settings
from app.models import Chunk
from app.prompt_loader import select_chunks
from app.rag.index import get_chunks, get_model, open_collection, search
from app.rag.keyword import keyword_search, merge_ranks
from app.rag.rerank import get_reranker, rerank

logger = logging.getLogger(__name__)

# Chunks taken from each search before they are merged or re-ranked.
CANDIDATES = 20

EMPTY_INDEX = "The search index is empty. Run python -m app.rag.index first."


class EmptyIndexError(RuntimeError):
    """The policies have not been indexed yet."""


@dataclass(frozen=True)
class SearchOptions:
    """What to search, and how. The defaults are what the app uses."""

    department: str | None = None
    include_superseded: bool = False
    # Also search by exact words.
    keyword: bool = False
    # Reorder the results with a second, slower model.
    rerank: bool = False

    def filter(self) -> dict[str, Any] | None:
        """Return the metadata filter in Chroma's format."""
        conditions: list[dict[str, Any]] = []
        if not self.include_superseded:
            conditions.append({"status": "current"})
        if self.department is not None:
            conditions.append({"department": self.department})
        if len(conditions) > 1:
            return {"$and": conditions}
        return conditions[0] if conditions else None


DEFAULT_OPTIONS = SearchOptions()


@lru_cache
def get_collection() -> chromadb.Collection:
    return open_collection()


def retrieve(
    question: str,
    k: int | None = None,
    options: SearchOptions = DEFAULT_OPTIONS,
    queries: list[str] | None = None,
) -> list[Chunk]:
    """Return the k best chunks, best first, or none if the question is unrelated.

    k comes from settings unless another is given.
    If queries are given, they are searched instead of the question and the results are merged.
    """
    collection = get_collection()
    if collection.count() == 0:
        raise EmptyIndexError(EMPTY_INDEX)

    settings = get_settings()
    k = k or settings.search_results
    start = time.perf_counter()
    where = options.filter()
    count = max(k, CANDIDATES)
    queries = queries or [question]
    searches = [search(collection, query, count, where) for query in queries]
    best = max((results[0].similarity for results in searches if results), default=0.0)
    if best < settings.min_similarity:
        logger.info("Nothing relevant found: best similarity %.2f", best)
        return []

    rankings = [[result.chunk for result in results] for results in searches]
    if options.keyword:
        allowed = get_chunks(collection, where)
        rankings += [keyword_search(allowed, query, count) for query in queries]
    chunks = merge_ranks(*rankings)
    if options.rerank:
        chunks = rerank(question, chunks[:count])
    chunks = chunks[:k]
    logger.info(
        "Search finished",
        extra={
            "chunk_ids": [chunk.chunk_id for chunk in chunks],
            "best_similarity": round(best, 3),
            "seconds": round(time.perf_counter() - start, 3),
        },
    )
    return chunks


def prepare_search(options: SearchOptions = DEFAULT_OPTIONS) -> None:
    """Check the index and load the models, so the first question is not slow."""
    if get_collection().count() == 0:
        raise EmptyIndexError(EMPTY_INDEX)
    get_model()
    if options.rerank:
        get_reranker()


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m app.rag.retrieve "question"')
    try:
        budget = get_settings().context_token_budget
        chunks = retrieve(sys.argv[1])
    except (ConfigError, EmptyIndexError) as error:
        sys.exit(str(error))
    sent = select_chunks(chunks, budget)
    for rank, chunk in enumerate(chunks, start=1):
        note = "" if chunk in sent else " (over the token budget, not sent)"
        print(f"{rank}. {chunk.chunk_id}: {chunk.section} [{chunk.status}]{note}")
    if not chunks:
        print("Declined without calling Claude")


if __name__ == "__main__":
    main()
