"""Ask Claude to reword a question for the search. Each use is one paid call."""

import logging
from dataclasses import dataclass
from typing import Literal

from app.llm import ask_claude, estimate_cost, get_settings, reply_text, user_message
from app.prompt_loader import build_prompt

logger = logging.getLogger(__name__)

Style = Literal["rewrite", "multi_query"]
PROMPT_VERSIONS: dict[Style, str] = {"rewrite": "rewrite_v1", "multi_query": "multi_query_v1"}
QUERY_COUNTS: dict[Style, int] = {"rewrite": 1, "multi_query": 3}
# Covers Claude's thinking as well as the queries.
MAX_TOKENS = 1500


@dataclass(frozen=True)
class Reworded:
    queries: list[str]
    # Claude's reply was unusable, so only the original question is searched.
    failed: bool
    cost_usd: float | None


def reword(question: str, style: Style) -> Reworded:
    """Return the text to search for.

    "rewrite" replaces the question with one query. "multi_query" adds three to it.
    """
    prompt = build_prompt(PROMPT_VERSIONS[style], "", question)
    message = ask_claude(prompt.system, [user_message(prompt.user)], max_tokens=MAX_TOKENS)
    cost = estimate_cost(get_settings().claude_model, message)
    queries = [line.strip() for line in reply_text(message).splitlines() if line.strip()]
    if message.stop_reason != "end_turn" or len(queries) != QUERY_COUNTS[style]:
        logger.warning("Unusable %s reply, so the question is searched as it is", style)
        return Reworded([question], failed=True, cost_usd=cost)
    if style == "multi_query":
        queries = [question, *queries]
    return Reworded(queries, failed=False, cost_usd=cost)
