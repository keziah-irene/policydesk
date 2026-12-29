"""Ask Claude to judge whether an answer is faithful to its cited chunks, and relevant."""

from typing import Self

from anthropic.types import ToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.llm import ask_claude, user_message
from app.models import Chunk
from app.prompt_loader import build_prompt

PROMPT_VERSION = "judge_v1"
# Covers Claude's thinking as well as the verdict.
MAX_TOKENS = 2000
ATTEMPTS = 2

SUBMIT_VERDICT_TOOL: ToolParam = {
    "name": "submit_verdict",
    "description": "Submit the verdict on the answer.",
    "strict": True,
    "input_schema": {
        "type": "object",
        # The reasoning comes first, so the verdict follows from it.
        "properties": {
            "unsupported_claims": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Each claim in the answer that the context does not support.",
            },
            "reason": {"type": "string", "description": "Why, in one or two sentences."},
            "faithful": {"type": "boolean", "description": "True if every claim is supported."},
            "relevant": {
                "type": "boolean",
                "description": "True if the answer gives everything the question asks for.",
            },
        },
        "required": ["unsupported_claims", "reason", "faithful", "relevant"],
        "additionalProperties": False,
    },
}


class JudgeError(RuntimeError):
    """The judge gave no usable verdict."""


class Verdict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    unsupported_claims: list[str]
    reason: str = Field(min_length=1)
    faithful: bool
    relevant: bool

    @model_validator(mode="after")
    def check_claims(self) -> Self:
        if self.faithful == bool(self.unsupported_claims):
            raise ValueError("faithful must be true exactly when no claim is unsupported")
        return self

    @property
    def passed(self) -> bool:
        return self.faithful and self.relevant


def judge_answer(
    question: str, answer: str, cited_chunks: list[Chunk], model: str | None = None
) -> Verdict:
    """Judge one answer against only the chunks it cites. Asks again once if needed.

    Raises JudgeError if there is still no valid verdict.
    """
    prompt = build_prompt(PROMPT_VERSION, cited_chunks, question, answer)
    problem = ""
    for _ in range(ATTEMPTS):
        message = ask_claude(
            prompt.system,
            [user_message(prompt.user)],
            model=model,
            max_tokens=MAX_TOKENS,
            tools=[SUBMIT_VERDICT_TOOL],
        )
        calls = [block for block in message.content if block.type == "tool_use"]
        if message.stop_reason != "tool_use" or len(calls) != 1:
            problem = f"stopped with {message.stop_reason} and {len(calls)} tool calls"
            continue
        try:
            return Verdict.model_validate(calls[0].input)
        except ValidationError as error:
            problem = "; ".join(item["msg"] for item in error.errors())
    raise JudgeError(f"No valid verdict: {problem}")
