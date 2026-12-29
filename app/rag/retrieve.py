"""Find the policy chunks that best match a question.

To see them for one question (free): python -m app.rag.retrieve "How much annual leave do I get?"
"""

import sys
from functools import lru_cache

import chromadb

from app.config import ConfigError
from app.llm import get_settings
from app.prompt_loader import select_chunks
from app.rag.index import SearchResult, open_collection, search


class EmptyIndexError(RuntimeError):
    """The policies have not been indexed yet."""


@lru_cache
def get_collection() -> chromadb.Collection:
    return open_collection()


def retrieve(question: str, k: int = 5) -> list[SearchResult]:
    """Return the k chunks closest in meaning to the question, best first."""
    collection = get_collection()
    if collection.count() == 0:
        raise EmptyIndexError("The search index is empty. Run python -m app.rag.index first.")
    return search(collection, question, k)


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


if __name__ == "__main__":
    main()
