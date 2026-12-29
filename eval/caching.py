"""Try prompt caching on the fixed part of each prompt (Step 8.6).

Run from the project root: python -m eval.caching
This makes 4 paid Claude calls. Claude caches only a fixed part of at least 512 tokens, and
keeps it for 5 minutes, so a second run within that time starts with a cached prompt.
"""

import sys
from typing import Any

from anthropic import APIError
from anthropic.types import ToolParam

from app import answers, conversation
from app.config import PROJECT_ROOT, ConfigError
from app.documents import DocumentCatalogue
from app.llm import ask_claude, estimate_cost, get_settings, user_message
from app.main import CATALOGUE_PATH
from app.models import Chunk
from app.prompt_loader import build_prompt
from eval.common import save_results

# A fixed policy, so the results do not depend on the search.
SAMPLE_POLICY_PATH = PROJECT_ROOT / "data" / "samples" / "leave_policy_2026.txt"
SAMPLE_DOC_ID = "DOC-002"
QUESTIONS = ["How many unused leave days can I carry over?", "How many sick days do I get?"]
PROMPTS: list[tuple[str, str, list[ToolParam] | None]] = [
    ("/ask", answers.PROMPT_VERSION, [answers.SUBMIT_ANSWER_TOOL]),
    ("/ask/stream", conversation.PROMPT_VERSION, None),
]


def load_sample_chunks(catalogue: DocumentCatalogue) -> list[Chunk]:
    """Return the sample leave policy as a single chunk."""
    document = catalogue.get(SAMPLE_DOC_ID)
    return [
        Chunk(
            chunk_id=f"{SAMPLE_DOC_ID}-1",
            doc_id=SAMPLE_DOC_ID,
            section="Whole policy",
            text=SAMPLE_POLICY_PATH.read_text(encoding="utf-8"),
            department=document.department,
            status=document.status,
            effective_date=document.effective_date,
        )
    ]


def run_prompts() -> list[dict[str, Any]]:
    """Ask two questions with each prompt. The second should read what the first cached."""
    chunks = load_sample_chunks(DocumentCatalogue.load(CATALOGUE_PATH))
    results = []
    for endpoint, version, tools in PROMPTS:
        calls: list[dict[str, Any]] = []
        for question in QUESTIONS:
            prompt = build_prompt(version, chunks, question)
            message = ask_claude(
                prompt.system, [user_message(prompt.user)], tools=tools, cache_system=True
            )
            calls.append(
                {
                    "input_tokens": message.usage.input_tokens,
                    "output_tokens": message.usage.output_tokens,
                    "cache_write_tokens": message.usage.cache_creation_input_tokens or 0,
                    "cache_read_tokens": message.usage.cache_read_input_tokens or 0,
                    "cost_usd": estimate_cost(get_settings().claude_model, message),
                }
            )
        cached = calls[-1]["cache_read_tokens"] > 0
        results.append({"endpoint": endpoint, "prompt": version, "cached": cached, "calls": calls})
    return results


def main() -> None:
    try:
        model = get_settings().claude_model
        results = run_prompts()
    except (APIError, ConfigError) as error:
        sys.exit(f"Error: {error}")
    for result in results:
        print(f"{result['endpoint']}: {'cached' if result['cached'] else 'not cached'}")
        for call in result["calls"]:
            print(f"  {call}")
    print(f"Saved {save_results('caching.json', {'model': model, 'results': results})}")


if __name__ == "__main__":
    main()
