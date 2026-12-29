"""Wrapper around the Claude Messages API."""

from collections.abc import Iterable
from functools import lru_cache

from anthropic import Anthropic, omit
from anthropic.types import Message, MessageParam, ToolParam

from app.config import Settings, load_settings

# Covers Claude's thinking as well as the visible answer.
MAX_OUTPUT_TOKENS = 4096
TIMEOUT_SECONDS = 60.0


@lru_cache
def get_settings() -> Settings:
    return load_settings()


@lru_cache
def get_client() -> Anthropic:
    """Create one client and reuse it. The SDK retries temporary failures itself."""
    settings = get_settings()
    key = settings.anthropic_api_key.get_secret_value()
    if settings.anthropic_base_url:
        # Compatible services such as OpenRouter expect the key as a bearer token.
        return Anthropic(
            auth_token=key, base_url=settings.anthropic_base_url, timeout=TIMEOUT_SECONDS
        )
    return Anthropic(api_key=key, timeout=TIMEOUT_SECONDS)


def user_message(text: str) -> MessageParam:
    """Build a user message with one text content block."""
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def ask_claude(
    system: str,
    messages: Iterable[MessageParam],
    model: str | None = None,
    extra_body: dict[str, object] | None = None,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    tools: Iterable[ToolParam] | None = None,
) -> Message:
    """Send a conversation to Claude and return the full reply.

    The model comes from settings unless another is given.
    extra_body sends settings the SDK has no argument for, such as temperature.
    """
    return get_client().messages.create(
        model=model or get_settings().claude_model,
        max_tokens=max_tokens,
        system=[{"type": "text", "text": system}],
        messages=messages,
        tools=omit if tools is None else tools,
        extra_body=extra_body,
    )


def reply_text(message: Message) -> str:
    """Join the reply's text blocks, skipping others such as thinking."""
    return "".join(block.text for block in message.content if block.type == "text")
