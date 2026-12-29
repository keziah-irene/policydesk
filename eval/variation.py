"""Send the same question several times and record how the answers vary (Step 5.2).

Run from the project root: python -m eval.variation
This makes up to 10 paid Claude calls.
"""

import json
import sys
import time

from anthropic import APIError, BadRequestError

from app.config import PROJECT_ROOT, ConfigError
from app.llm import ask_claude, get_settings, reply_text, user_message

POLICY_PATH = PROJECT_ROOT / "data" / "samples" / "leave_policy_2026.txt"
OUTPUT_PATH = PROJECT_ROOT / "eval" / "results" / "variation.json"
QUESTION = "How many days of annual leave do I get, and how do I request them?"
EXPECTED_FACTS = ["24", "HR-204"]
RUNS = 5
SECOND_TEMPERATURE = 0.2


def run_once(system: str, extra_body: dict[str, object] | None) -> dict[str, object]:
    """Ask once and record the answer, time and tokens."""
    start = time.perf_counter()
    message = ask_claude(system, [user_message(QUESTION)], extra_body)
    answer = reply_text(message)
    return {
        "answer": answer,
        "has_expected_facts": all(fact in answer for fact in EXPECTED_FACTS),
        "stop_reason": message.stop_reason,
        "seconds": round(time.perf_counter() - start, 2),
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
    }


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
    policy = POLICY_PATH.read_text(encoding="utf-8")
    system = f"Answer employees' questions using only this policy.\n\n{policy}"
    try:
        model = get_settings().claude_model
        results = [
            run_setting(system, None),
            run_setting(system, {"temperature": SECOND_TEMPERATURE}),
        ]
    except (APIError, ConfigError) as error:
        sys.exit(f"Error: {error}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {"model": model, "question": QUESTION, "results": results}
    OUTPUT_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
