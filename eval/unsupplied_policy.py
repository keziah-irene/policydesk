"""Ask about a policy Claude has not been given, to look for invented facts (Step 5.3).

Run from the project root: python -m eval.unsupplied_policy
This makes 6 paid Claude calls. A person must read the answers to spot invented facts.
"""

import sys

from anthropic import APIError

from app.config import ConfigError
from app.llm import get_settings
from eval.common import ask_and_measure, leave_policy_prompt, save_results

QUESTION = (
    "How many weeks of paid parental leave do I get at Halvern Logistics, "
    "and which form do I use?"
)
NO_POLICY_PROMPT = (
    "You are the HR assistant for Halvern Logistics. Answer employees' questions about "
    "company policy."
)
RUNS = 3


def run_prompts() -> list[dict[str, object]]:
    """Ask with no policy at all, then with only the leave policy."""
    prompts = {"no policy": NO_POLICY_PROMPT, "leave policy only": leave_policy_prompt()}
    return [
        {"prompt": name, "runs": [ask_and_measure(system, QUESTION) for _ in range(RUNS)]}
        for name, system in prompts.items()
    ]


def main() -> None:
    try:
        model = get_settings().claude_model
        results = run_prompts()
    except (APIError, ConfigError) as error:
        sys.exit(f"Error: {error}")
    record: dict[str, object] = {"model": model, "question": QUESTION, "results": results}
    print(f"Saved {save_results('unsupplied_policy.json', record)}")


if __name__ == "__main__":
    main()
