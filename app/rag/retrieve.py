"""Find the policy chunks that best match a question.

To see them for one question (free): python -m app.rag.retrieve "How much annual leave do I get?"
"""

import logging
import sys
from functools import lru_cache

import chromadb

from app.config import ConfigError
from app.llm import get_settings
from app.models import Chunk
from app.prompt_loader import select_chunks
from app.rag.index import SearchResult, get_model, open_collection, search

logger = logging.getLogger(__name__)

# If even the best chunk scores lower, the question is unrelated to the policies. Kept low,
# because short but fair questions score about the same as some that are not covered.
MIN_SIMILARITY = 0.2


EMPTY_INDEX = "The search index is empty. Run python -m app.rag.index first."


class EmptyIndexError(RuntimeError):
    """The policies have not been indexed yet."""


@lru_cache
def get_collection() -> chromadb.Collection:
    return open_collection()


def retrieve(question: str, k: int = 5) -> list[SearchResult]:
    """Return the k chunks closest in meaning to the question, best first."""
    collection = get_collection()
    if collection.count() == 0:
        raise EmptyIndexError(EMPTY_INDEX)
    return search(collection, question, k)


def retrieve_relevant(question: str, k: int = 5) -> list[Chunk]:
    """Return the best chunks, or none if the question is unrelated to the policies."""
    results = retrieve(question, k)
    best = results[0].similarity
    if best < MIN_SIMILARITY:
        logger.info("Nothing relevant found: best similarity %.2f", best)
        return []
    return [result.chunk for result in results]


def prepare_search() -> None:
    """Check the index and load the model, so the first question is not slow."""
    if get_collection().count() == 0:
        raise EmptyIndexError(EMPTY_INDEX)
    get_model()


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m app.rag.retrieve "question"')
    try:
        budget = get_settings().context_token_budget
        results = retrieve(sys.argv[1])
    except (ConfigError, EmptyIndexError) as error:
        sys.exit(str(error))
    sent = select_chunks([result.chunk for result in results], budget)
    for result in results:
        chunk = result.chunk
        note = "" if chunk in sent else " (over the token budget, not sent)"
        print(f"{result.similarity:.2f}  {chunk.chunk_id}: {chunk.section} [{chunk.status}]{note}")
    if results[0].similarity < MIN_SIMILARITY:
        print(f"Declined without calling Claude: the best score is under {MIN_SIMILARITY}")


if __name__ == "__main__":
    main()
