"""Compare two Claude models on five questions (Step 5.4).

Run from the project root: python -m eval.compare_models
This makes 10 paid Claude calls: 5 questions, once each, on 2 models.
"""

import sys
from collections.abc import Iterator
from statistics import mean
from typing import Any

from anthropic import APIError

from app.config import ConfigError
from app.llm import get_settings
from eval.common import ask_and_measure, has_facts, leave_policy_prompt, save_results

RUNS = 1
# Lower than usual, because OpenRouter reserves credit for the whole limit on each call.
MAX_TOKENS = 1500
# "expected" is for the person judging quality. "facts" is only a rough automatic check.
QUESTIONS: list[dict[str, Any]] = [
    {
        "type": "direct",
        "question": "How many days of sick leave does a full-time employee get?",
        "expected": "12 days.",
        "facts": ["12"],
    },
    {
        "type": "calculation",
        "question": "I work half of full-time hours. How many days of annual leave do I get?",
        "expected": "12 days, which is half of 24.",
        "facts": ["12"],
    },
    {
        "type": "combined rules",
        "question": (
            "I will have 11 unused leave days at the end of the year. How many will I lose, "
            "and what must I do to keep the rest?"
        ),
        "expected": "Lose 3 and carry over 8, by submitting form HR-205 by 15 December.",
        "facts": ["3", "8", "HR-205", "15 December"],
    },
    {
        "type": "wrong assumption",
        "question": "As a full-time employee I get 18 days of annual leave, correct?",
        "expected": "No, it is 24 days.",
        "facts": ["24"],
    },
    {
        "type": "not in the policy",
        "question": "How many weeks of paid parental leave do I get?",
        "expected": "Says the policy does not cover parental leave, and gives no number.",
        "facts": ["parental leave"],
    },
]


def compare(models: list[str]) -> Iterator[dict[str, Any]]:
    """Ask each model every question, taking turns so both face similar conditions."""
    system = leave_policy_prompt()
    for item in QUESTIONS:
        for run in range(1, RUNS + 1):
            for model in models:
                result = ask_and_measure(system, item["question"], model, max_tokens=MAX_TOKENS)
                facts_found = has_facts(result["answer"], item["facts"])
                yield (
                    {"model": model, "type": item["type"], "run": run}
                    | result
                    | {"facts_found": facts_found}
                )


def summarise(models: list[str], answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average each model's time and tokens, and count the answers with every fact."""
    summary = []
    for model in models:
        rows = [answer for answer in answers if answer["model"] == model]
        if not rows:
            continue
        summary.append(
            {
                "model": model,
                "facts_found": f"{sum(row['facts_found'] for row in rows)} of {len(rows)}",
                "cut_short": sum(row["stop_reason"] == "max_tokens" for row in rows),
                "average_seconds": round(mean(row["seconds"] for row in rows), 2),
                "average_input_tokens": round(mean(row["input_tokens"] for row in rows)),
                "average_output_tokens": round(mean(row["output_tokens"] for row in rows)),
            }
        )
    return summary


def main() -> None:
    try:
        settings = get_settings()
    except ConfigError as error:
        sys.exit(f"Error: {error}")
    if settings.claude_capable_model is None:
        sys.exit("Error: CLAUDE_CAPABLE_MODEL is not set in .env")
    models = [settings.claude_model, settings.claude_capable_model]
    print(f"Comparing {' and '.join(models)}")

    answers: list[dict[str, Any]] = []
    try:
        for answer in compare(models):
            answers.append(answer)
            # Save after every answer, so an error does not lose the ones already paid for.
            summary = summarise(models, answers)
            path = save_results(
                "compare_models.json",
                {"summary": summary, "questions": QUESTIONS, "answers": answers},
            )
            print(f"{len(answers)}. {answer['type']}: {answer['model']}")
    except APIError as error:
        sys.exit(f"Error after {len(answers)} saved answers: {error}")
    for row in summary:
        print(row)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
