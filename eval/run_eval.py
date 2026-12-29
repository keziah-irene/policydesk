"""Measure how well the search finds the source chunks of the golden questions (Step 11).

Run from the project root: python -m eval.run_eval [experiment]
The results go in eval/results, in a file named after the experiment. The default is "baseline".
"rewrite" and "multi_query" make one paid Claude call for each of the 16 questions. The others
run on this computer and are free. --held-out is only for the final run.
"""

import argparse
import sys
import time
from dataclasses import asdict
from statistics import mean
from typing import Any

from anthropic import APIError

from app.config import ConfigError
from app.llm import get_settings
from app.rag.chunk import CHUNK_WORDS, OVERLAP_WORDS
from app.rag.index import EMBEDDING_MODEL
from app.rag.rerank import RERANK_MODEL
from app.rag.retrieve import (
    CANDIDATES,
    EmptyIndexError,
    SearchOptions,
    get_collection,
    prepare_search,
    retrieve,
)
from app.rag.reword import PROMPT_VERSIONS, Reworded, Style, reword
from eval.common import save_results
from eval.golden import GoldenQuestion, Split, load_golden

K_VALUES = [3, 5, 10]
# Each changes one thing. The options are written out, so the app's defaults cannot change them.
EXPERIMENTS = {
    "baseline": SearchOptions(include_superseded=True, keyword=False, rerank=False),
    "filter": SearchOptions(include_superseded=False, keyword=False, rerank=False),
    "keyword": SearchOptions(include_superseded=False, keyword=True, rerank=False),
    "rerank": SearchOptions(include_superseded=False, keyword=False, rerank=True),
    "keyword_rerank": SearchOptions(include_superseded=False, keyword=True, rerank=True),
    "rewrite": SearchOptions(include_superseded=False, keyword=False, rerank=False),
    "multi_query": SearchOptions(include_superseded=False, keyword=False, rerank=False),
}
# Experiments in which Claude rewords the question first.
REWORD_STYLES: dict[str, Style] = {"rewrite": "rewrite", "multi_query": "multi_query"}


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


def evaluate(
    questions: list[GoldenQuestion], options: SearchOptions, style: Style | None = None
) -> dict[str, Any]:
    """Search once for each answerable question, then score the top 3, 5 and 10 chunks."""
    details, found, seconds = [], [], []
    superseded = 0
    rewordings: list[Reworded] = []
    questions = [question for question in questions if question.answerable]
    for question in questions:
        start = time.perf_counter()
        queries = None
        if style:
            rewordings.append(reword(question.question, style))
            queries = rewordings[-1].queries
        chunks = retrieve(question.question, max(K_VALUES), options, queries)
        seconds.append(time.perf_counter() - start)
        ids = [chunk.chunk_id for chunk in chunks]
        superseded += any(chunk.status == "superseded" for chunk in chunks[:5])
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
                "found": ids,
            }
            | ({"queries": queries} if queries else {})
        )
    costs = [item.cost_usd for item in rewordings if item.cost_usd is not None]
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
        "questions_with_superseded_in_top_5": superseded,
        # Includes the Claude call, if there is one.
        "average_search_ms": round(mean(seconds) * 1000, 1),
        "average_claude_cost_usd": round(mean(costs), 6) if costs else None,
        "unusable_rewordings": sum(item.failed for item in rewordings),
        "questions": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the search on the golden questions.")
    parser.add_argument("experiment", nargs="?", default="baseline", choices=EXPERIMENTS)
    parser.add_argument("--held-out", action="store_true", help="only for the final run")
    args = parser.parse_args()
    split: Split = "held_out" if args.held_out else "tune"
    name = args.experiment + ("_held_out" if args.held_out else "")
    options = EXPERIMENTS[args.experiment]
    style = REWORD_STYLES.get(args.experiment)

    try:
        prepare_search(options)
        # The first search is slower, so it is not timed.
        retrieve("How much leave do I get?", options=options)
        results = evaluate(load_golden(split), options, style)
    except (APIError, ConfigError, EmptyIndexError) as error:
        sys.exit(f"Error: {error}")
    configuration = {
        "split": split,
        "options": asdict(options),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "chunks_indexed": get_collection().count(),
        "reword_prompt": PROMPT_VERSIONS[style] if style else None,
        "claude_model": get_settings().claude_model if style else None,
        "candidates": CANDIDATES,
        "rerank_model": RERANK_MODEL if options.rerank else None,
        "k_values": K_VALUES,
    }

    print(f"{len(results['questions'])} answerable questions ({name})\n")
    print(f"{'k':>3}  Hit rate  Recall  Precision    MRR")
    for k, metrics in results["metrics"].items():
        print(
            f"{k:>3}  {metrics['hit_rate']:8.3f}  {metrics['recall']:6.3f}"
            f"  {metrics['precision']:9.3f}  {metrics['mrr']:5.3f}"
        )
    print(f"\nAverage search time: {results['average_search_ms']} ms")
    if style:
        print(f"Average Claude cost for each question: ${results['average_claude_cost_usd']}")
        print(f"Unusable rewordings: {results['unusable_rewordings']}")
    superseded = results["questions_with_superseded_in_top_5"]
    print(f"Questions with a superseded chunk in the top 5: {superseded}")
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
