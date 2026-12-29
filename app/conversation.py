"""Answer a follow-up question using the earlier conversation."""

from collections.abc import Iterator

from anthropic.types import MessageParam

from app.answers import check_stop_reason
from app.llm import estimate_tokens, get_settings, stream_claude, user_message
from app.models import ChatMessage, Chunk
from app.prompt_loader import build_prompt, remove_tags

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


def stream_answer(messages: list[ChatMessage], chunks: list[Chunk]) -> Iterator[str]:
    """Yield the answer to the last message. Raises AnswerError if the reply is unusable."""
    *history, question = messages
    prompt = build_prompt(PROMPT_VERSION, chunks, question.content)
    # Claude rejects empty messages, which removing our tags could leave behind.
    earlier = [
        (message.role, remove_tags(message.content) or "(empty)")
        for message in recent_turns(history, get_settings().history_token_budget)
    ]
    conversation: list[MessageParam] = [
        user_message(text) if role == "user" else {"role": "assistant", "content": text}
        for role, text in earlier
    ]
    conversation.append(user_message(prompt.user))
    reply = yield from stream_claude(prompt.system, conversation)
    check_stop_reason(reply)
