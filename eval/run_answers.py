"""Answer the golden questions the way /ask does, and save the answers (Step 13).

Run from the project root: python -m eval.run_answers
This makes about 20 paid Claude calls. --held-out is only for the final run.
"""

import argparse
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from anthropic import APIError

from app.answers import PROMPT_VERSION, AnswerError, answer_question
from app.config import ConfigError
from app.documents import DocumentCatalogue
from app.llm import get_client, get_settings
from app.rag.chunk import CATALOGUE_PATH
from app.rag.retrieve import EmptyIndexError, prepare_search, retrieve
from eval.common import allow_any_text, save_results
from eval.golden import GoldenQuestion, Split, load_golden

CALLS_AT_ONCE = 4


def answer_one(
    question: GoldenQuestion, catalogue: DocumentCatalogue, k: int | None = None
) -> dict[str, Any]:
    """Answer one question and record what was found, sent and cited."""
    start = time.perf_counter()
    chunks = retrieve(question.question, k)
    record: dict[str, Any] = {
        "id": question.id,
        "type": question.type,
        "question": question.question,
        "expected_answer": question.expected_answer,
        "answerable": question.answerable,
        "source_chunk_ids": question.source_chunk_ids,
        "retrieved": [chunk.chunk_id for chunk in chunks],
        "answered": None,
        "answer": None,
        "cited": [],
        "error": None,
    }
    try:
        response = answer_question(question.question, chunks, catalogue)
        record["answered"] = response.answered
        record["answer"] = response.answer
        record["cited"] = [citation.chunk_id for citation in response.citations]
    except AnswerError as error:
        record["error"] = str(error)
    record["seconds"] = round(time.perf_counter() - start, 2)
    return record


def answer_all(
    questions: list[GoldenQuestion], catalogue: DocumentCatalogue
) -> Iterator[dict[str, Any]]:
    with ThreadPoolExecutor(CALLS_AT_ONCE) as pool:
        try:
            yield from pool.map(lambda question: answer_one(question, catalogue), questions)
        finally:
            # After an error, do not start the calls that are still waiting.
            pool.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    allow_any_text()
    parser = argparse.ArgumentParser(description="Answer the golden questions.")
    parser.add_argument("--held-out", action="store_true", help="only for the final run")
    split: Split = "held_out" if parser.parse_args().held_out else "tune"
    filename = "answers_held_out.json" if split == "held_out" else "answers.json"

    records: list[dict[str, Any]] = []
    try:
        model = get_settings().claude_model
        get_client()  # Created once here, before the calls run side by side.
        prepare_search()
        for record in answer_all(load_golden(split), DocumentCatalogue.load(CATALOGUE_PATH)):
            records.append(record)
            # Save after every answer, so an error does not lose the ones already paid for.
            path = save_results(
                filename, {"model": model, "prompt": PROMPT_VERSION, "answers": records}
            )
            print(f"{record['id']} {record['question']}\n    {record['answer'] or record['error']}")
    except (APIError, ConfigError, EmptyIndexError) as error:
        sys.exit(f"Error after {len(records)} saved answers: {error}")

    covered = [record for record in records if record["answerable"]]
    uncovered = [record for record in records if not record["answerable"]]
    print(f"\nAnswered, of the questions the policies cover: "
          f"{sum(record['answered'] is True for record in covered)} of {len(covered)}")
    print(f"Declined, of the questions they do not: "
          f"{sum(record['answered'] is False for record in uncovered)} of {len(uncovered)}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
