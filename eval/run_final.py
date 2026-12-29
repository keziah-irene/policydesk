"""Run the held-out questions once, and report every target (Step 13.8).

Run from the project root: python -m eval.run_final
This makes about 18 paid Claude calls. The result stands as it is, so a finished run cannot be
repeated. If an error stops it, the same command carries on with the questions that are left.
To show the saved result again without paying: python -m eval.run_final --show
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from typing import Any

from anthropic import APIError

from app.answers import PROMPT_VERSION
from app.config import ConfigError
from app.documents import DocumentCatalogue
from app.llm import get_client, get_settings
from app.rag.chunk import CATALOGUE_PATH
from app.rag.retrieve import EmptyIndexError, prepare_search
from eval.common import allow_any_text, save_results
from eval.golden import load_golden
from eval.judge import PROMPT_VERSION as JUDGE_VERSION
from eval.label import load_chunks, load_json
from eval.run_practice import run_one

CALLS_AT_ONCE = 4
RESULTS_FILE = "final.json"


def recall_at_5(record: dict[str, Any]) -> float:
    sources = record["source_chunk_ids"]
    return sum(source in record["retrieved"][:5] for source in sources) / len(sources)


def score_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one split. Declining a covered question is not counted as a faithful answer."""
    covered = [record for record in records if record["answerable"]]
    uncovered = [record for record in records if not record["answerable"]]
    return {
        "recall_at_5": round(mean(recall_at_5(record) for record in covered), 3),
        "faithful": sum(bool(r["judge"]) and r["judge"]["faithful"] for r in covered),
        "covered": len(covered),
        "declined": sum(record["answered"] is False for record in uncovered),
        "uncovered": len(uncovered),
    }


def load_tuning() -> list[dict[str, Any]]:
    """Join the saved tuning answers with the judge's verdicts on them."""
    verdicts = {r["golden_id"]: r for r in load_json("judge_answers.json")["results"]}
    records = []
    for answer in load_json("answers.json")["answers"]:
        verdict = verdicts.get(answer["id"])
        if answer["answered"] and (verdict is None or verdict["answer"] != answer["answer"]):
            raise ValueError(
                "The tuning answers and scores do not match. Run python -m eval.run_judge answers."
            )
        records.append(answer | {"judge": verdict["judge"] if verdict else None})
    return records


def build_report(tuning: dict[str, Any], held_out: dict[str, Any], agreed: int) -> list[dict[str, Any]]:
    """Compare every target with the result."""
    faithful = held_out["faithful"] / held_out["covered"]
    declined = tuning["declined"] + held_out["declined"]
    rows = [
        ("Recall@5", "at least 0.85", held_out["recall_at_5"], held_out["recall_at_5"] >= 0.85),
        (
            "Faithful answers", "at least 90%",
            f"{held_out['faithful']} of {held_out['covered']}", faithful >= 0.9,
        ),
        (
            "Not covered and declined, all 30 questions", "at least 5 of 6",
            f"{declined} of {tuning['uncovered'] + held_out['uncovered']}", declined >= 5,
        ),
        ("Human and judge agreement", "at least 12 of 15", f"{agreed} of 15", agreed >= 12),
    ]
    return [
        {"measure": measure, "target": target, "result": result, "met": met}
        for measure, target, result, met in rows
    ]


def show(saved: dict[str, Any]) -> None:
    for record in saved["results"]:
        print(f"\n{record['id']} {record['cause'] or 'passed'}: {'; '.join(record['problems'])}")
        print(f"    Question: {record['question']}\n    Expected: {record['expected_answer']}")
        print(f"    Answer:   {record['answer'] or record['error']}")
    print()
    for row in saved["report"]:
        met = "met" if row["met"] else "NOT MET"
        print(f"{row['measure']}: {row['result']} (target {row['target']}): {met}")


def load_saved() -> dict[str, Any] | None:
    try:
        saved: dict[str, Any] = load_json(RESULTS_FILE)
    except FileNotFoundError:
        return None
    return saved


def main() -> None:
    allow_any_text()
    parser = argparse.ArgumentParser(description="Run the held-out questions once.")
    parser.add_argument("--show", action="store_true", help="show the saved result (free)")
    show_only = parser.parse_args().show
    saved = load_saved()
    if saved and saved["complete"]:
        show(saved)
        if not show_only:
            sys.exit("\nThe final run is already done, so nothing was run again.")
        return
    if show_only:
        sys.exit("The final run is not finished. Run python -m eval.run_final.")

    records: list[dict[str, Any]] = saved["results"] if saved else []
    try:
        # Everything that can fail for free is checked before the first paid call.
        tuning = score_split(load_tuning())
        agreed = load_json("judge_agreement.json")["summary"]["agreed"]
        settings = get_settings()
        k = settings.search_results
        details = {
            "model": settings.claude_model, "prompt": PROMPT_VERSION,
            "judge_prompt": JUDGE_VERSION, "search_results": k,
        }
        if saved and any(saved[name] != value for name, value in details.items()):
            raise ValueError("the settings changed since the run started, so it cannot carry on")
        get_client()  # Created once here, before the calls run side by side.
        prepare_search()
        catalogue, chunks = DocumentCatalogue.load(CATALOGUE_PATH), load_chunks()
        done = {record["id"] for record in records}
        questions = [question for question in load_golden("held_out") if question.id not in done]
        with ThreadPoolExecutor(CALLS_AT_ONCE) as pool:
            try:
                for record in pool.map(
                    lambda question: run_one(question, k, catalogue, chunks, settings.claude_model),
                    questions,
                ):
                    records.append(record)
                    # Save each time, so an error does not lose the answers already paid for.
                    save_results(RESULTS_FILE, {"complete": False} | details | {"results": records})
                    print(f"{record['id']} done")
            finally:
                # After an error, do not start the calls that are still waiting.
                pool.shutdown(wait=False, cancel_futures=True)
    except FileNotFoundError as error:
        sys.exit(f"Missing results: {error.filename}. Run the tuning answers and judge first.")
    except (APIError, ConfigError, EmptyIndexError, ValueError) as error:
        sys.exit(f"Error after {len(records)} saved answers: {error}")
    held_out = score_split(records)
    final = {"complete": True} | details | {
        "report": build_report(tuning, held_out, agreed),
        "held_out": held_out, "tuning": tuning, "results": records,
    }
    path = save_results(RESULTS_FILE, final)
    show(final)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
