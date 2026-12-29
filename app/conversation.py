"""Answer a follow-up question using the earlier conversation."""

from collections.abc import Iterator

from anthropic.types import MessageParam

from app.answers import check_stop_reason
from app.llm import estimate_tokens, get_settings, stream_claude, user_message
from app.models import ChatMessage, Chunk
from app.prompt_loader import ABSTAIN_ANSWER, assemble_prompt, remove_tags

PROMPT_VERSION = "chat_v1"


def recent_turns(history: list[ChatMessage], token_budget: int) -> list[ChatMessage]:
    """Keep the newest turns that fit the budget. A turn is a question and its replies."""
    turns: list[list[ChatMessage]] = []
    for message in history:
        if message.role == "user":
            turns.append([message])
        elif turns:  # a reply with no question before it is dropped
            turns[-1].append(message)

    kept: list[ChatMessage] = []
    for turn in reversed(turns):
        token_budget -= sum(estimate_tokens(message.content) for message in turn)
        if token_budget < 0:
            break
        kept = turn + kept
    return kept


def search_text(messages: list[ChatMessage]) -> str:
    """Return the last two questions, newest first, to search with.

    A follow-up such as "Which form do I use for that?" finds nothing useful alone.
    """
    questions = [message.content for message in messages if message.role == "user"]
    return "\n".join(reversed(questions[-2:]))


def stream_answer(messages: list[ChatMessage], chunks: list[Chunk]) -> Iterator[str]:
    """Yield the answer to the last message. Raises AnswerError if the reply is unusable.

    With no chunks, it declines without calling Claude.
    """
    *history, question = messages
    settings = get_settings()
    prompt, sent_chunks = assemble_prompt(
        PROMPT_VERSION, question.content, chunks, settings.context_token_budget
    )
    if not sent_chunks:
        yield ABSTAIN_ANSWER
        return
    # Claude rejects empty messages, which removing our tags could leave behind.
    earlier = [
        (message.role, remove_tags(message.content) or "(empty)")
        for message in recent_turns(history, settings.history_token_budget)
    ]
    conversation: list[MessageParam] = [
        user_message(text) if role == "user" else {"role": "assistant", "content": text}
        for role, text in earlier
    ]
    conversation.append(user_message(prompt.user))
    reply = yield from stream_claude(prompt.system, conversation)
    check_stop_reason(reply)
