"""Helpers shared by the experiments."""

import io
import json
import sys
import time
from pathlib import Path

from app.config import PROJECT_ROOT
from app.llm import MAX_OUTPUT_TOKENS, ask_claude, reply_text, user_message

POLICY_PATH = PROJECT_ROOT / "data" / "samples" / "leave_policy_2026.txt"
RESULTS_FOLDER = PROJECT_ROOT / "eval" / "results"


def leave_policy_prompt() -> str:
    """A system prompt that holds the synthetic leave policy."""
    policy = POLICY_PATH.read_text(encoding="utf-8")
    return f"Answer employees' questions using only this policy.\n\n{policy}"


def ask_and_measure(
    system: str,
    question: str,
    model: str | None = None,
    extra_body: dict[str, object] | None = None,
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> dict[str, object]:
    """Ask once and record the answer, time and tokens."""
    start = time.perf_counter()
    message = ask_claude(system, [user_message(question)], model, extra_body, max_tokens)
    return {
        "answer": reply_text(message),
        "stop_reason": message.stop_reason,
        "seconds": round(time.perf_counter() - start, 2),
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
    }


def has_facts(answer: object, facts: list[str]) -> bool:
    """Check that every fact appears. This is a rough check, so read the answers too."""
    return all(fact.lower() in str(answer).lower() for fact in facts)


def allow_any_text() -> None:
    """Print a question mark for a character the terminal cannot show, instead of failing."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")


def save_results(filename: str, record: dict[str, object]) -> Path:
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    path = RESULTS_FOLDER / filename
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
