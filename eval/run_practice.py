"""Find failures with the practice questions, and see if sending more chunks helps (Step 13.5).

Run from the project root: python -m eval.run_practice
Each question is answered with 5 chunks and with 12, then judged. This makes about 75 paid
Claude calls. To list the saved failures again without paying: python -m eval.run_practice --show
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from typing import Any

from anthropic import APIError

from app.answers import PROMPT_VERSION
from app.config import ConfigError
from app.documents import DocumentCatalogue
from app.llm import get_client, get_settings
from app.models import Chunk
from app.rag.chunk import CATALOGUE_PATH
from app.rag.retrieve import EmptyIndexError, prepare_search
from eval.common import allow_any_text, save_results
from eval.golden import GoldenQuestion, load_golden
from eval.judge import PROMPT_VERSION as JUDGE_VERSION
from eval.label import load_chunks, load_json
from eval.run_answers import answer_one
from eval.run_judge import judge_item

RESULT_COUNTS = [5, 12]
CALLS_AT_ONCE = 4
RESULTS_FILE = "practice.json"


def find_problems(record: dict[str, Any]) -> list[str]:
    """List what is wrong with one judged answer. An empty list means it passed."""
    problems = []
    missing = set(record["source_chunk_ids"]) - set(record["retrieved"])
    if missing:
        problems.append(f"not found: {', '.join(sorted(missing))}")
    if record["error"]:
        problems.append(f"no valid answer: {record['error']}")
    elif record["answered"] and not record["answerable"]:
        problems.append("answered, but no policy covers it")
    elif not record["answered"] and record["answerable"]:
        problems.append("declined, but a policy covers it")
    if record["answered"]:
        if record["judge"] is None:
            problems.append("not judged")
        else:
            problems += [f"not {name}" for name in ("faithful", "relevant") if not record["judge"][name]]
    return problems


def classify(record: dict[str, Any]) -> str | None:
    """Return the cause of a failure, or None for a pass.

    If a needed chunk was not found, Claude could not have answered fully, so it is retrieval.
    """
    if not find_problems(record):
        return None
    missing = set(record["source_chunk_ids"]) - set(record["retrieved"])
    return "retrieval" if missing else "generation"


def run_one(
    question: GoldenQuestion, k: int, catalogue: DocumentCatalogue, chunks: dict[str, Chunk], model: str
) -> dict[str, Any]:
    """Answer a question with k chunks, judge the answer, and classify any failure."""
    record = {"k": k, "judge": None} | answer_one(question, catalogue, k)
    if record["answered"]:
        record |= {"judge": judge_item(record, chunks, model)["judge"]}
    return record | {"problems": find_problems(record), "cause": classify(record)}


def summarise(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        str(k): {"questions": len(group)}
        | {
            name: sum(record["cause"] == cause for record in group)
            for name, cause in [("passed", None), ("retrieval", "retrieval"), ("generation", "generation")]
        }
        for k in RESULT_COUNTS
        if (group := [record for record in records if record["k"] == k])
    }


def show(records: list[dict[str, Any]]) -> None:
    for record in records:
        if record["cause"]:
            print(f"\n{record['id']} with {record['k']} chunks: {record['cause']}")
            print(f"    {'; '.join(record['problems'])}\n    Question: {record['question']}")
            print(f"    Expected: {record['expected_answer']}\n    Answer:   {record['answer']}")
    print()
    for k, counts in summarise(records).items():
        print(f"{k} chunks: " + ", ".join(f"{name} {count}" for name, count in counts.items()))


def main() -> None:
    allow_any_text()
    parser = argparse.ArgumentParser(description="Find failures with the practice questions.")
    parser.add_argument("--show", action="store_true", help="show the saved results (free)")
    if parser.parse_args().show:
        try:
            show(load_json(RESULTS_FILE)["results"])
        except FileNotFoundError:
            sys.exit("There are no results yet. Run python -m eval.run_practice first.")
        return

    records: list[dict[str, Any]] = []
    try:
        model = get_settings().claude_model
        get_client()  # Created once here, before the calls run side by side.
        prepare_search()
        catalogue, chunks = DocumentCatalogue.load(CATALOGUE_PATH), load_chunks()
        jobs = list(product(RESULT_COUNTS, load_golden("practice")))
        with ThreadPoolExecutor(CALLS_AT_ONCE) as pool:
            try:
                for record in pool.map(
                    lambda job: run_one(job[1], job[0], catalogue, chunks, model), jobs
                ):
                    records.append(record)
                    # Save each time, so an error does not lose the answers already paid for.
                    saved = {"model": model, "prompt": PROMPT_VERSION, "judge_prompt": JUDGE_VERSION}
                    path = save_results(
                        RESULTS_FILE, saved | {"summary": summarise(records), "results": records}
                    )
                    print(f"{len(records)} of {len(jobs)}: {record['id']} {record['cause'] or 'passed'}")
            finally:
                # After an error, do not start the calls that are still waiting.
                pool.shutdown(wait=False, cancel_futures=True)
    except (APIError, ConfigError, EmptyIndexError) as error:
        sys.exit(f"Error after {len(records)} saved answers: {error}")
    show(records)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
