"""Load a versioned prompt template and fill in the policy text and question."""

import re
from typing import NamedTuple

from app.config import PROJECT_ROOT

PROMPTS_FOLDER = PROJECT_ROOT / "app" / "prompts"
SYSTEM_MARKER = "=== SYSTEM ==="
USER_MARKER = "=== USER ==="
# The prompts tell Claude to reply with exactly this when the context has no answer.
ABSTAIN_ANSWER = "I can't find this in the policies provided."


class Prompt(NamedTuple):
    system: str
    user: str


def build_prompt(version: str, context: str, question: str) -> Prompt:
    """Return the system and user parts of a template such as answer_v1."""
    template = (PROMPTS_FOLDER / f"{version}.txt").read_text(encoding="utf-8")
    system, user = template.removeprefix(SYSTEM_MARKER).split(USER_MARKER)
    values = {"context": _remove_tags(context), "question": _remove_tags(question)}
    # Filled in one pass, so text such as {question} inside a policy is left alone.
    user = re.sub(r"\{(context|question)\}", lambda match: values[match[1]], user)
    return Prompt(system.strip(), user.strip())


def _remove_tags(text: str) -> str:
    """Remove our own delimiters, so the text cannot close its section early."""
    return re.sub(r"<\s*/?\s*(?:context|question)\s*>", "", text, flags=re.IGNORECASE).strip()
