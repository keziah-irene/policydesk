"""Wrapper around the Claude Messages API."""

import logging
import math
import time
from collections.abc import Generator, Iterable
from functools import lru_cache

from anthropic import Anthropic, APIError, APITimeoutError, RateLimitError, omit
from anthropic.types import Message, MessageParam, ToolParam

from app.config import Settings, load_settings

logger = logging.getLogger(__name__)

# Covers Claude's thinking as well as the visible answer.
MAX_OUTPUT_TOKENS = 4096
# For each attempt. Answers normally take about 2 seconds.
TIMEOUT_SECONDS = 30.0
# The SDK retries timeouts, rate limits and server errors, waiting about 0.5, 1 then 2 seconds.
MAX_RETRIES = 3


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
            timeout=TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
        )
    return Anthropic(api_key=key, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES)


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
    start = time.perf_counter()
    model = model or get_settings().claude_model
    message = get_client().messages.create(
        model=model,
        max_tokens=max_tokens,
        system=[{"type": "text", "text": system}],
        messages=messages,
        tools=omit if tools is None else tools,
        extra_body=extra_body,
    )
    log_usage(model, message, time.perf_counter() - start)
    return message


def stream_claude(
    system: str, messages: Iterable[MessageParam]
) -> Generator[str, None, Message]:
    """Yield Claude's text as it arrives, then return the full reply."""
    start = time.perf_counter()
    model = get_settings().claude_model
    with get_client().messages.stream(
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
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


def estimate_cost(model: str, message: Message) -> float | None:
    """Return the cost in USD, or None if the model's prices are not in settings."""
    settings = get_settings()
    input_price, output_price = settings.input_price_per_mtok, settings.output_price_per_mtok
    if model != settings.claude_model or input_price is None or output_price is None:
        return None
    usage = message.usage
    return (usage.input_tokens * input_price + usage.output_tokens * output_price) / 1_000_000


def log_usage(model: str, message: Message, seconds: float) -> None:
    """Log what one call used. Questions and answers are not logged."""
    cost = estimate_cost(model, message)
    logger.info(
        "Claude call: model=%s input_tokens=%d output_tokens=%d seconds=%.2f cost_usd=%s",
        model,
        message.usage.input_tokens,
        message.usage.output_tokens,
        seconds,
        "unknown" if cost is None else f"{cost:.6f}",
    )


def estimate_tokens(text: str) -> int:
    """Roughly count tokens without calling the API. Three characters each errs on the high side."""
    return math.ceil(len(text) / 3)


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
