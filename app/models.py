"""Data models shared across the application."""

from dataclasses import dataclass
from datetime import date
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["current", "superseded"]


class Document(BaseModel):
    """One cleaned catalogue record."""

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    department: str = Field(min_length=1)
    effective_date: date
    status: Status
    file_path: str = Field(min_length=1)


@dataclass(frozen=True)
class Section:
    """One numbered section of a policy. Every parser returns these."""

    doc_id: str
    heading: str
    text: str
    # The page the section starts on. Only PDF files have pages.
    page: int | None = None


@dataclass(frozen=True)
class Chunk:
    """A piece of policy text, with the details needed to filter and cite it."""

    chunk_id: str
    doc_id: str
    section: str
    text: str
    department: str
    status: Status
    effective_date: date


class AskRequest(BaseModel):
    # Spaces are removed before the length check, so a blank question is rejected.
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=500)
    department: str | None = None
    include_superseded: bool = False


class ChatMessage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    """A conversation, oldest message first, ending with the new question."""

    messages: list[ChatMessage] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def check_last_message(self) -> Self:
        if self.messages[-1].role != "user":
            raise ValueError("the last message must be from the user")
        return self


class SubmittedAnswer(BaseModel):
    """What Claude sends to the submit_answer tool."""

    # Strict, so a value of the wrong type is rejected instead of converted.
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    answered: bool
    chunk_ids: list[str]

    @model_validator(mode="after")
    def check_chunk_ids(self) -> Self:
        if self.answered and not self.chunk_ids:
            raise ValueError("chunk_ids needs at least one id when answered is true")
        if not self.answered and self.chunk_ids:
            raise ValueError("chunk_ids must be empty when answered is false")
        return self


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str


class AskResponse(BaseModel):
    answer: str
    answered: bool
    citations: list[Citation]


class Holiday(BaseModel):
    """One public holiday. The aliases are the external API's field names."""

    date: date
    name: str
    country_code: str = Field(validation_alias="countryCode")
    national_holiday: bool = Field(validation_alias="nationalHoliday")
    # Regions that observe the holiday, or None when it is not regional.
    subdivision_codes: list[str] | None = Field(validation_alias="subdivisionCodes")
    holiday_types: list[str] = Field(validation_alias="holidayTypes")
