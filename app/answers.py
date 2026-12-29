"""Get an answer from Claude through a tool, check it, and build the API response."""

import logging

from anthropic.types import Message, MessageParam, ToolParam, ToolResultBlockParam
from pydantic import ValidationError

from app.documents import DocumentCatalogue
from app.llm import ask_claude, get_settings, user_message
from app.models import AskResponse, Chunk, Citation, SubmittedAnswer
from app.prompt_loader import ABSTAIN_ANSWER, assemble_prompt

logger = logging.getLogger(__name__)

PROMPT_VERSION = "answer_v4"

# The prompt tells Claude to call this tool. The API could force the call instead, but
# Haiku then skips its thinking, and newer Sonnet and Opus models reject the request.
SUBMIT_ANSWER_TOOL: ToolParam = {
    "name": "submit_answer",
    "description": "Submit the final answer to the employee's question.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "The answer shown to the employee."},
            "answered": {
                "type": "boolean",
                "description": "True only if the context answers the question.",
            },
            "chunk_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The id of every chunk the answer relies on.",
            },
        },
        "required": ["answer", "answered", "chunk_ids"],
        "additionalProperties": False,
    },
}


class AnswerError(RuntimeError):
    """Claude gave no usable answer. The message is safe to show to the user."""


class InvalidAnswerError(ValueError):
    """Claude's reply is not a valid answer. The message says what to correct."""


def read_submission(message: Message) -> SubmittedAnswer:
    """Find the submit_answer call in Claude's reply and validate its input."""
    calls = [
        block
        for block in message.content
        if block.type == "tool_use" and block.name == SUBMIT_ANSWER_TOOL["name"]
    ]
    if len(calls) != 1:
        raise InvalidAnswerError(f"Call submit_answer exactly once, not {len(calls)} times")
    try:
        return SubmittedAnswer.model_validate(calls[0].input)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, item['loc'])) or 'input'}: {item['msg']}"
            for item in error.errors()
        )
        raise InvalidAnswerError(problems) from error


def build_response(
    submission: SubmittedAnswer, chunks: list[Chunk], catalogue: DocumentCatalogue
) -> AskResponse:
    """Turn a valid submission into the API response.

    Claude only names chunk ids. Document ids and titles come from our own records.
    """
    if not submission.answered:
        # Our own sentence is used, so a declined answer cannot contain invented facts.
        return AskResponse(answer=ABSTAIN_ANSWER, answered=False, citations=[])

    supplied = {chunk.chunk_id: chunk for chunk in chunks}
    cited = list(dict.fromkeys(submission.chunk_ids))  # removes repeats, keeps the order
    unknown = [chunk_id for chunk_id in cited if chunk_id not in supplied]
    if unknown:
        raise InvalidAnswerError(f"chunk_ids not in the context: {', '.join(unknown)}")
    citations = [
        Citation(
            chunk_id=chunk_id,
            doc_id=supplied[chunk_id].doc_id,
            title=catalogue.get(supplied[chunk_id].doc_id).title,
        )
        for chunk_id in cited
    ]
    return AskResponse(answer=submission.answer, answered=True, citations=citations)


def check_stop_reason(message: Message) -> None:
    """Raise an error for a reply that should not be read as an answer."""
    if message.stop_reason == "refusal":
        raise AnswerError("Claude refused to answer this question.")
    if message.stop_reason in ("max_tokens", "model_context_window_exceeded"):
        raise AnswerError("Claude's answer was cut off before it was complete.")
    if message.stop_reason not in ("tool_use", "end_turn"):
        raise AnswerError("Claude stopped before giving an answer.")
    # Thinking alone counts as empty, because it holds no answer.
    if not any(
        block.type == "tool_use" or (block.type == "text" and block.text.strip())
        for block in message.content
    ):
        raise AnswerError("Claude returned an empty answer.")


def repair_messages(message: Message, problem: str) -> list[MessageParam]:
    """Return Claude's reply followed by a request to correct it."""
    request = f"Your answer was not accepted. {problem}. Call submit_answer once, corrected."
    # Every tool call needs a result, or the API rejects the conversation.
    results: list[ToolResultBlockParam] = [
        {"type": "tool_result", "tool_use_id": block.id, "content": request, "is_error": True}
        for block in message.content
        if block.type == "tool_use"
    ]
    return [
        {"role": "assistant", "content": message.content},
        {"role": "user", "content": results} if results else user_message(request),
    ]


def log_answer(response: AskResponse, sent_chunks: list[Chunk], repaired: bool = False) -> None:
    """Log the outcome, without the question or the answer."""
    logger.info(
        "Question finished",
        extra={
            "answered": response.answered,
            "cited": [citation.chunk_id for citation in response.citations],
            "chunks_sent": len(sent_chunks),
            "repaired": repaired,
            "prompt": PROMPT_VERSION,
        },
    )


def answer_question(
    question: str, chunks: list[Chunk], catalogue: DocumentCatalogue
) -> AskResponse:
    """Ask Claude about the chunks, best first, and return a checked answer.

    Only the chunks that fit the context budget are sent, and only those can be cited.
    With no chunks, it declines without calling Claude.
    An invalid answer gets one repair attempt. Raises AnswerError if there is no valid answer.
    """
    budget = get_settings().context_token_budget
    prompt, sent_chunks = assemble_prompt(PROMPT_VERSION, question, chunks, budget)
    if not sent_chunks:
        response = AskResponse(answer=ABSTAIN_ANSWER, answered=False, citations=[])
        log_answer(response, sent_chunks)
        return response
    messages = [user_message(prompt.user)]

    def ask() -> Message:
        # The tool and system prompt never change, and are just long enough to cache.
        message = ask_claude(
            prompt.system, messages, tools=[SUBMIT_ANSWER_TOOL], cache_system=True
        )
        check_stop_reason(message)
        return message

    message = ask()
    try:
        response = build_response(read_submission(message), sent_chunks, catalogue)
        log_answer(response, sent_chunks)
        return response
    except InvalidAnswerError as error:
        logger.warning("Invalid answer, asking for a repair: %s", error)
        messages += repair_messages(message, str(error))
    try:
        response = build_response(read_submission(ask()), sent_chunks, catalogue)
        log_answer(response, sent_chunks, repaired=True)
        return response
    except InvalidAnswerError as error:
        logger.warning("Invalid answer after the repair: %s", error)
        raise AnswerError("Claude's answer was still invalid after one repair attempt.") from error
