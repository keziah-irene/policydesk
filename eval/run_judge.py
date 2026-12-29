"""Run the Claude judge (Steps 13.1 to 13.4).

Run from the project root. Each makes about 16 paid Claude calls:
  python -m eval.run_judge agreement   compare the judge with the 15 human labels
  python -m eval.run_judge bias        check whether length changes the verdict
  python -m eval.run_judge answers     judge every answer from eval.run_answers
The 15 human labels must be finished first, so nobody sees the judge's scores while labelling.
The judge uses CLAUDE_MODEL. Add --capable to use CLAUDE_CAPABLE_MODEL, which costs more.
"""

import argparse
import json
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from anthropic import APIError

from app.config import ConfigError
from app.llm import get_client, get_settings
from app.models import Chunk
from eval.common import allow_any_text, save_results
from eval.golden import load_golden
from eval.judge import PROMPT_VERSION, JudgeError, judge_answer
from eval.label import CASES_PATH, LABEL_COUNT, load_chunks, load_json, load_labels

CALLS_AT_ONCE = 4


def check_labels() -> None:
    """Stop unless a person has finished labelling."""
    count = len(load_labels())
    if count != LABEL_COUNT:
        raise ValueError(
            f"{count} of {LABEL_COUNT} answers are labelled. Run python -m eval.label first."
        )


def load_agreement_items() -> list[dict[str, Any]]:
    return [
        label.model_dump(exclude={"faithful", "relevant"})
        | {"human": {"faithful": label.faithful, "relevant": label.relevant}}
        for label in load_labels()
    ]


def load_bias_items() -> list[dict[str, Any]]:
    questions = {question.id: question.question for question in load_golden()}
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["bias"]
    return [case | {"question": questions[case["golden_id"]]} for case in cases]


def load_answer_items() -> list[dict[str, Any]]:
    return [
        {"golden_id": answer["id"]} | {key: answer[key] for key in ("question", "answer", "cited")}
        for answer in load_json("answers.json")["answers"]
        if answer["answered"]
    ]


def judge_item(item: dict[str, Any], chunks: dict[str, Chunk], model: str) -> dict[str, Any]:
    """Judge one item. The judge sees only the question, the answer and the cited chunks."""
    cited = [chunks[chunk_id] for chunk_id in item["cited"]]
    try:
        verdict = judge_answer(item["question"], item["answer"], cited, model)
    except JudgeError as error:
        return item | {"judge": None, "passed": None, "error": str(error)}
    return item | {"judge": verdict.model_dump(), "passed": verdict.passed}


def judge_all(
    items: list[dict[str, Any]], chunks: dict[str, Chunk], model: str
) -> Iterator[dict[str, Any]]:
    with ThreadPoolExecutor(CALLS_AT_ONCE) as pool:
        try:
            yield from pool.map(lambda item: judge_item(item, chunks, model), items)
        finally:
            # After an error, do not start the calls that are still waiting.
            pool.shutdown(wait=False, cancel_futures=True)


def agrees(result: dict[str, Any], check: str) -> bool:
    return bool(result["judge"]) and result["judge"][check] == result["human"][check]


def summarise_agreement(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Count agreement on both checks, on each check, and on the overall pass or fail."""
    checks = ("faithful", "relevant")
    return {
        "answers": len(results),
        "agreed": sum(all(agrees(result, check) for check in checks) for result in results),
        "agreed_on_faithful": sum(agrees(result, "faithful") for result in results),
        "agreed_on_relevant": sum(agrees(result, "relevant") for result in results),
        "agreed_on_pass_or_fail": sum(
            bool(result["judge"])
            and all(result["judge"][check] for check in checks)
            == all(result["human"][check] for check in checks)
            for result in results
        ),
    }


def summarise_bias(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Count passes by length. Without bias, short and long get the same number."""
    return {
        f"{'correct' if correct else 'wrong'}_{length}_passed": sum(
            result["passed"] is True
            for result in results
            if result["correct"] == correct and result["length"] == length
        )
        for correct in (True, False)
        for length in ("short", "long")
    } | {"answers_in_each_group": len(results) // 4}


def summarise_answers(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "answers": len(results),
        "faithful": sum(bool(r["judge"]) and r["judge"]["faithful"] for r in results),
        "relevant": sum(bool(r["judge"]) and r["judge"]["relevant"] for r in results),
        "passed": sum(result["passed"] is True for result in results),
    }


MODES = {
    "agreement": (load_agreement_items, summarise_agreement),
    "bias": (load_bias_items, summarise_bias),
    "answers": (load_answer_items, summarise_answers),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Claude judge.")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--capable", action="store_true", help="use CLAUDE_CAPABLE_MODEL")
    args = parser.parse_args()
    load_items, summarise = MODES[args.mode]

    allow_any_text()
    results: list[dict[str, Any]] = []
    try:
        check_labels()
        items = load_items()
        settings = get_settings()
        model = settings.claude_capable_model if args.capable else settings.claude_model
        if model is None:
            sys.exit("Set CLAUDE_CAPABLE_MODEL in .env to use --capable.")
        get_client()  # Created once here, before the calls run side by side.
        chunks = load_chunks()
        print(f"Judging {len(items)} answers with {model}")
        for result in judge_all(items, chunks, model):
            results.append(result)
            # Save after every verdict, so an error does not lose the ones already paid for.
            summary = summarise(results)
            path = save_results(
                f"judge_{args.mode}.json",
                {"model": model, "prompt": PROMPT_VERSION, "summary": summary, "results": results},
            )
            print_result(result)
    except FileNotFoundError:
        sys.exit("There are no answers yet. Run python -m eval.run_answers first.")
    except (APIError, ConfigError, ValueError) as error:
        sys.exit(f"Error after {len(results)} saved verdicts: {error}")
    print()
    for name, value in summary.items():
        print(f"{name.replace('_', ' ')}: {value}")
    print(f"Saved {path}")


def print_result(result: dict[str, Any]) -> None:
    verdict = result["judge"]
    if verdict is None:
        print(f"{result['golden_id']} ERROR: {result['error']}")
        return
    print(
        f"{result['golden_id']} faithful={verdict['faithful']} relevant={verdict['relevant']}"
        f"\n    {result['answer'][:100]}\n    {verdict['reason']}"
    )
    if "human" in result and not (agrees(result, "faithful") and agrees(result, "relevant")):
        print(f"    DISAGREES with the human: {result['human']}")


if __name__ == "__main__":
    main()
