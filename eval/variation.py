"""Send the same question several times and record how the answers vary (Step 5.2).

Run from the project root: python -m eval.variation
This makes up to 10 paid Claude calls.
"""

import sys

from anthropic import APIError, BadRequestError

from app.config import ConfigError
from app.llm import get_settings
from eval.common import ask_and_measure, has_facts, leave_policy_prompt, save_results

QUESTION = "How many days of annual leave do I get, and how do I request them?"
EXPECTED_FACTS = ["24", "HR-204"]
RUNS = 5
SECOND_TEMPERATURE = 0.2


def run_once(system: str, extra_body: dict[str, object] | None) -> dict[str, object]:
    run = ask_and_measure(system, QUESTION, extra_body=extra_body)
    return run | {"has_expected_facts": has_facts(run["answer"], EXPECTED_FACTS)}


def run_setting(system: str, extra_body: dict[str, object] | None) -> dict[str, object]:
    """Repeat the question with one setting, or record that the setting was rejected."""
    try:
        runs = [run_once(system, extra_body) for _ in range(RUNS)]
    except BadRequestError as error:
        if extra_body is None:
            raise
        return {"setting": extra_body, "accepted": False, "reason": error.message}
    return {
        "setting": extra_body or "default",
        "accepted": True,
        "different_answers": len({run["answer"] for run in runs}),
        "runs": runs,
    }


def main() -> None:
    system = leave_policy_prompt()
    try:
        model = get_settings().claude_model
        results = [
            run_setting(system, None),
            run_setting(system, {"temperature": SECOND_TEMPERATURE}),
        ]
    except (APIError, ConfigError) as error:
        sys.exit(f"Error: {error}")
    record: dict[str, object] = {"model": model, "question": QUESTION, "results": results}
    print(f"Saved {save_results('variation.json', record)}")


if __name__ == "__main__":
    main()
