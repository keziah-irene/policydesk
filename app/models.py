"""Data models shared across the application."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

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
    question: str = Field(min_length=3, max_length=500)
    department: str | None = None
    include_superseded: bool = False


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str


class AskResponse(BaseModel):
    answer: str
    answered: bool
    citations: list[Citation]
