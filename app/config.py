"""Application settings, loaded from environment variables and .env."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


class ConfigError(RuntimeError):
    """The application settings are missing or invalid."""


class Settings(BaseSettings):
    # A blank value in .env counts as not set, so a blank API key is missing.
    model_config = SettingsConfigDict(
        env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    # SecretStr keeps the key out of logs and printed settings.
    anthropic_api_key: SecretStr
    claude_model: str
    # Only for comparing two models (Step 5).
    claude_capable_model: str | None = None
    # Only for a service compatible with the Claude API. Blank means Anthropic.
    anthropic_base_url: str | None = None
    # USD per million tokens for claude_model. Without them, the cost is logged as unknown.
    input_price_per_mtok: float | None = Field(default=None, ge=0)
    output_price_per_mtok: float | None = Field(default=None, ge=0)
    # Earlier conversation sent with a follow-up question.
    history_token_budget: int = Field(default=1000, gt=0)
    # Larger requests are rejected before they are sent.
    max_input_tokens: int = Field(default=8000, gt=0)
    # Policy text sent with each question. Lower-ranked chunks that do not fit are left out.
    context_token_budget: int = Field(default=2000, gt=0)
    # Policy chunks found for each question. With 5, questions that ask several things at once
    # missed a chunk they needed (Step 13.5).
    search_results: int = Field(default=12, gt=0)
    # If even the best chunk scores lower, the question is unrelated to the policies. Kept low,
    # because short but fair questions score about the same as some that are not covered.
    min_similarity: float = Field(default=0.2, ge=0, le=1)
    # Covers Claude's thinking as well as the visible answer.
    max_output_tokens: int = Field(default=4096, gt=0)
    # For each attempt. Answers normally take about 2 seconds.
    claude_timeout_seconds: float = Field(default=30.0, gt=0)
    # The SDK retries timeouts, rate limits and server errors, waiting longer each time.
    claude_max_retries: int = Field(default=3, ge=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    """Load the settings, or raise ConfigError naming each setting to fix."""
    try:
        return Settings(_env_file=env_file)
    except ValidationError as error:
        problems = "; ".join(
            f"{str(item['loc'][0]).upper()}: {item['msg']}" for item in error.errors()
        )
    # Raised outside the except block because Pydantic's error can show the values.
    raise ConfigError(
        f"Invalid settings: {problems}. Copy .env.example to .env and fill in the values."
    )
