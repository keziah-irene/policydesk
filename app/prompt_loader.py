"""Load a versioned prompt template and fill in the policy text and question."""

import logging
import re
from typing import NamedTuple

from app.config import PROJECT_ROOT
from app.llm import estimate_tokens
from app.models import Chunk

logger = logging.getLogger(__name__)

PROMPTS_FOLDER = PROJECT_ROOT / "app" / "prompts"
SYSTEM_MARKER = "=== SYSTEM ==="
USER_MARKER = "=== USER ==="
# The prompts tell Claude to reply with exactly this when the context has no answer.
ABSTAIN_ANSWER = "I can't find this in the policies provided."


class Prompt(NamedTuple):
    system: str
    user: str


def build_prompt(
    version: str, context: str | list[Chunk], question: str, answer: str = ""
) -> Prompt:
    """Return the system and user parts of a template such as answer_v1.

    The context is plain policy text, or chunks that Claude can cite by id.
    The answer is only used by the prompts that judge one.
    """
    template = (PROMPTS_FOLDER / f"{version}.txt").read_text(encoding="utf-8")
    system, user = template.removeprefix(SYSTEM_MARKER).split(USER_MARKER)
    text = remove_tags(context) if isinstance(context, str) else _format_chunks(context)
    values = {"context": text, "question": remove_tags(question), "answer": remove_tags(answer)}
    # Filled in one pass, so text such as {question} inside a policy is left alone.
    user = re.sub(r"\{(context|question|answer)\}", lambda match: values[match[1]], user)
    return Prompt(system.strip(), user.strip())


def assemble_prompt(
    version: str, question: str, chunks: list[Chunk], token_budget: int
) -> tuple[Prompt, list[Chunk]]:
    """Build a prompt from the chunks that fit the budget, best first.

    Also returns those chunks, because they are the only ones Claude may cite.
    """
    selected = select_chunks(chunks, token_budget)
    return build_prompt(version, selected, question), selected


def select_chunks(chunks: list[Chunk], token_budget: int) -> list[Chunk]:
    """Keep chunks in rank order, stopping before the first that goes over the budget."""
    for count in range(len(chunks)):
        if estimate_tokens(_format_chunks(chunks[: count + 1])) > token_budget:
            logger.warning("Context budget reached: using %d of %d chunks", count, len(chunks))
            return chunks[:count]
    return chunks


def _format_chunks(chunks: list[Chunk]) -> str:
    """Wrap each chunk in a tag that shows its id, so Claude can cite it."""
    return "\n".join(
        f'<chunk id="{chunk.chunk_id}">\n{remove_tags(chunk.text)}\n</chunk>' for chunk in chunks
    )


def remove_tags(text: str) -> str:
    """Remove our own delimiters, so the text cannot close its section early."""
    pattern = r"<\s*/?\s*(?:context|question|answer|chunk\b[^>]*)\s*>"
    return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
