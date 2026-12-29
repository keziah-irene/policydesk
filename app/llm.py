"""Wrapper around the Claude Messages API."""

import json
import logging
import math
import time
from collections.abc import Generator
from functools import lru_cache

from anthropic import Anthropic, APIError, APITimeoutError, RateLimitError, omit
from anthropic.types import Message, MessageParam, TextBlockParam, ToolParam
from pydantic import BaseModel

from app.config import Settings, load_settings

logger = logging.getLogger(__name__)

# Real calls averaged about 2.7 bytes per token, so this estimate is slightly high.
BYTES_PER_TOKEN = 2.5
# Claude adds its own instructions to a request that has tools.
TOOL_OVERHEAD_TOKENS = 400
# Prices of cached tokens compared with normal input tokens, for Haiku 5.5.
CACHE_WRITE_RATE = 1.25
CACHE_READ_RATE = 0.1


class RequestTooLargeError(ValueError):
    """The request is over the token limit, so it was not sent."""


@lru_cache
def get_settings() -> Settings:
    return load_settings()


@lru_cache
def get_client() -> Anthropic:
    """Create one client and reuse it."""
    settings = get_settings()
    key = settings.anthropic_api_key.get_secret_value()
    if settings.anthropic_base_url:
        # Compatible services such as OpenRouter expect the key as a bearer token.
        return Anthropic(
            auth_token=key,
            base_url=settings.anthropic_base_url,
            timeout=settings.claude_timeout_seconds,
            max_retries=settings.claude_max_retries,
        )
    return Anthropic(
        api_key=key,
        timeout=settings.claude_timeout_seconds,
        max_retries=settings.claude_max_retries,
    )


def user_message(text: str) -> MessageParam:
    """Build a user message with one text content block."""
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def ask_claude(
    system: str,
    messages: list[MessageParam],
    model: str | None = None,
    extra_body: dict[str, object] | None = None,
    max_tokens: int | None = None,
    tools: list[ToolParam] | None = None,
    cache_system: bool = False,
) -> Message:
    """Send a conversation to Claude and return the full reply.

    The model and max_tokens come from settings unless others are given.
    extra_body sends settings the SDK has no argument for, such as temperature.
    cache_system asks Claude to cache the fixed part: the tools and system prompt.
    """
    settings = get_settings()
    model = model or settings.claude_model
    check_size(model, system, messages, tools)
    system_block: TextBlockParam = {"type": "text", "text": system}
    if cache_system:
        system_block["cache_control"] = {"type": "ephemeral"}
    start = time.perf_counter()
    message = get_client().messages.create(
        model=model,
        max_tokens=max_tokens or settings.max_output_tokens,
        system=[system_block],
        messages=messages,
        tools=omit if tools is None else tools,
        extra_body=extra_body,
    )
    log_usage(model, message, time.perf_counter() - start)
    return message


def stream_claude(
    system: str, messages: list[MessageParam]
) -> Generator[str, None, Message]:
    """Yield Claude's text as it arrives, then return the full reply."""
    settings = get_settings()
    model = settings.claude_model
    check_size(model, system, messages)
    start = time.perf_counter()
    with get_client().messages.stream(
        model=model,
        max_tokens=settings.max_output_tokens,
        system=[{"type": "text", "text": system}],
        messages=messages,
    ) as stream:
        started = False
        try:
            for event in stream:
                if event.type == "message_start":
                    started = True
                elif event.type == "text":
                    yield event.text
        finally:
            # Also runs if the reader disconnects, because the tokens so far are still billed.
            if started:
                message = stream.current_message_snapshot
                log_usage(model, message, time.perf_counter() - start)
    return message


def check_size(
    model: str, system: str, messages: list[MessageParam], tools: list[ToolParam] | None = None
) -> None:
    """Raise RequestTooLargeError if the request is over the token limit."""
    limit = get_settings().max_input_tokens
    tokens = count_tokens(model, system, messages, tools)
    if tokens > limit:
        logger.warning("Request not sent: about %d input tokens, limit %d", tokens, limit)
        raise RequestTooLargeError(
            f"The request is too large: about {tokens} tokens, and the limit is {limit}."
        )


def count_tokens(
    model: str, system: str, messages: list[MessageParam], tools: list[ToolParam] | None = None
) -> int:
    """Count a request's input tokens, or estimate them if they cannot be counted."""
    # OpenRouter has no token counting endpoint, so only Anthropic is asked.
    if get_settings().anthropic_base_url is None:
        try:
            count = get_client().messages.count_tokens(
                model=model, system=system, messages=messages, tools=tools or omit
            )
            return count.input_tokens
        except APIError as error:
            logger.warning("Could not count tokens, using an estimate: %s", error)
    # The repair request holds SDK objects, which need converting before they can be measured.
    text = json.dumps([messages, tools or []], default=BaseModel.model_dump, ensure_ascii=False)
    return estimate_tokens(system + text) + (TOOL_OVERHEAD_TOKENS if tools else 0)


def estimate_cost(model: str, message: Message) -> float | None:
    """Return the cost in USD, or None if the model's prices are not in settings."""
    settings = get_settings()
    input_price, output_price = settings.input_price_per_mtok, settings.output_price_per_mtok
    if model != settings.claude_model or input_price is None or output_price is None:
        return None
    usage = message.usage
    # input_tokens leaves out cached tokens, which have their own prices.
    input_tokens = (
        usage.input_tokens
        + (usage.cache_creation_input_tokens or 0) * CACHE_WRITE_RATE
        + (usage.cache_read_input_tokens or 0) * CACHE_READ_RATE
    )
    return (input_tokens * input_price + usage.output_tokens * output_price) / 1_000_000


def log_usage(model: str, message: Message, seconds: float) -> None:
    """Log what one call used. Questions and answers are not logged."""
    cost = estimate_cost(model, message)
    logger.info(
        "Claude call",
        extra={
            "model": model,
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
            "cache_write_tokens": message.usage.cache_creation_input_tokens or 0,
            "cache_read_tokens": message.usage.cache_read_input_tokens or 0,
            "stop_reason": message.stop_reason,
            "seconds": round(seconds, 2),
            "cost_usd": None if cost is None else round(cost, 6),
        },
    )


def estimate_tokens(text: str) -> int:
    """Roughly count tokens without calling the API.

    Bytes are used because other alphabets take more tokens for each character.
    """
    return math.ceil(len(text.encode()) / BYTES_PER_TOKEN)


def api_error_message(error: APIError) -> str:
    """Log a failed call and return a message that is safe to show to the user."""
    logger.error("Claude call failed: %s: %s", type(error).__name__, error)
    if isinstance(error, APITimeoutError):
        return "Claude did not reply in time. Try again later."
    if isinstance(error, RateLimitError):
        return "Claude is receiving too many requests. Try again later."
    return "The request to Claude failed. Try again later."


def reply_text(message: Message) -> str:
    """Join the reply's text blocks, skipping others such as thinking."""
    return "".join(block.text for block in message.content if block.type == "text")
