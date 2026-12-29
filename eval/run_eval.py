"""Measure how well the search finds the source chunks of the golden questions (Step 11).

Run from the project root: python -m eval.run_eval [name]
This runs on this computer and makes no Claude calls. The results go in eval/results/name.json,
and the name is "baseline" unless another is given. --held-out is only for the final run.
"""

import argparse
import sys
import time
from statistics import mean
from typing import Any

from app.rag.chunk import CHUNK_WORDS, OVERLAP_WORDS
from app.rag.index import EMBEDDING_MODEL
from app.rag.retrieve import EmptyIndexError, get_collection, prepare_search, retrieve
from eval.common import save_results
from eval.golden import GoldenQuestion, Split, load_golden

K_VALUES = [3, 5, 10]


def score(found: list[str], sources: list[str], k: int) -> dict[str, float]:
    """Score one question's top k chunk IDs, given best first, against its source chunks."""
    ranks = [rank for rank, chunk_id in enumerate(found[:k], start=1) if chunk_id in sources]
    return {
        "hit_rate": 1.0 if ranks else 0.0,  # at least one source was found
        "recall": len(ranks) / len(sources),  # the share of the sources that were found
        "precision": len(ranks) / k,  # the share of the k chunks that are sources
        "mrr": 1 / ranks[0] if ranks else 0.0,  # 1 if a source is first, 0.5 if second
    }


def average(scores: list[dict[str, float]]) -> dict[str, float]:
    return {name: round(mean(item[name] for item in scores), 3) for name in scores[0]}


def evaluate(questions: list[GoldenQuestion]) -> dict[str, Any]:
    """Search once for each answerable question, then score the top 3, 5 and 10 chunks."""
    details, found, seconds = [], [], []
    questions = [question for question in questions if question.answerable]
    for question in questions:
        start = time.perf_counter()
        results = retrieve(question.question, max(K_VALUES))
        seconds.append(time.perf_counter() - start)
        ids = [result.chunk.chunk_id for result in results]
        found.append(ids)
        details.append(
            {
                "id": question.id,
                "type": question.type,
                "question": question.question,
                # None means the chunk was not in the results at all.
                "source_ranks": {
                    source: ids.index(source) + 1 if source in ids else None
                    for source in question.source_chunk_ids
                },
                "best_similarity": round(results[0].similarity, 3),
                "found": ids,
            }
        )
    return {
        "metrics": {
            str(k): average(
                [
                    score(ids, question.source_chunk_ids, k)
                    for ids, question in zip(found, questions, strict=True)
                ]
            )
            for k in K_VALUES
        },
        "average_search_ms": round(mean(seconds) * 1000, 1),
        "questions": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the search on the golden questions.")
    parser.add_argument("name", nargs="?", help="name of the results file")
    parser.add_argument("--held-out", action="store_true", help="only for the final run")
    args = parser.parse_args()
    split: Split = "held_out" if args.held_out else "tune"
    name = args.name or ("held_out" if args.held_out else "baseline")

    try:
        prepare_search()
    except EmptyIndexError as error:
        sys.exit(str(error))
    retrieve("warm up")  # The first search is slower, so it is not timed.
    results = evaluate(load_golden(split))
    configuration = {
        "split": split,
        "search": "vector only",
        "embedding_model": EMBEDDING_MODEL,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "chunks_indexed": get_collection().count(),
        "superseded_policies": "included",
        "k_values": K_VALUES,
    }

    print(f"{len(results['questions'])} answerable questions ({split})\n")
    print(f"{'k':>3}  Hit rate  Recall  Precision    MRR")
    for k, metrics in results["metrics"].items():
        print(
            f"{k:>3}  {metrics['hit_rate']:8.3f}  {metrics['recall']:6.3f}"
            f"  {metrics['precision']:9.3f}  {metrics['mrr']:5.3f}"
        )
    print(f"\nAverage search time: {results['average_search_ms']} ms")
    print("\nSources outside the top 5:")
    for item in results["questions"]:
        for source, rank in item["source_ranks"].items():
            if rank is None or rank > 5:
                place = f"rank {rank}" if rank else "not in the top 10"
                print(f"  {item['id']} {source}: {place} ({item['type']})")
    path = save_results(f"{name}.json", {"configuration": configuration} | results)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
