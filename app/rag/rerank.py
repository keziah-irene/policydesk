"""Put retrieved chunks in a better order with a model that reads each one with the question.

The model runs on this computer. It is downloaded once from Hugging Face.
"""

from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING

from app.models import Chunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
# As with the embedding model, only one thread may use it at a time.
RERANK_LOCK = Lock()


@lru_cache
def get_reranker() -> "CrossEncoder":
    # Imported here because it takes many seconds, and most commands do not need it.
    from sentence_transformers import CrossEncoder
    from transformers.utils import logging

    logging.disable_progress_bar()
    try:
        return CrossEncoder(RERANK_MODEL, device="cpu", local_files_only=True)
    except OSError:
        return CrossEncoder(RERANK_MODEL, device="cpu")  # downloads it


def score_pairs(question: str, texts: list[str]) -> list[float]:
    """Score how well each text answers the question. Higher is better."""
    with RERANK_LOCK:
        scores: list[float] = (
            get_reranker().predict([(question, text) for text in texts]).tolist()
        )
    return scores


def rerank(question: str, chunks: list[Chunk]) -> list[Chunk]:
    """Return the chunks in order of how well they answer the question, best first."""
    if not chunks:
        return []
    scores = score_pairs(question, [chunk.text for chunk in chunks])
    ranked = sorted(zip(scores, chunks, strict=True), key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in ranked]
