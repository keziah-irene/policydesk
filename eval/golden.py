"""Load the golden questions used to measure search and answers.

A question with no source chunks is not covered by any policy, so PolicyDesk should decline it.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from app.config import PROJECT_ROOT

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden.json"
# Harder questions for finding failures to fix. They are not part of the final scores.
PRACTICE_PATH = PROJECT_ROOT / "eval" / "practice.json"

Split = Literal["tune", "held_out", "practice"]


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: Split
    # What makes the question hard, such as a form code or a superseded policy.
    type: str
    question: str = Field(min_length=3, max_length=500)
    expected_answer: str = Field(min_length=1)
    # Every chunk needed for a full answer. Only current policies count.
    source_chunk_ids: list[str]

    @property
    def answerable(self) -> bool:
        return bool(self.source_chunk_ids)


def load_golden(split: Split = "tune") -> list[GoldenQuestion]:
    """Return one split. The held-out questions are only for the final run, so ask by name."""
    path = PRACTICE_PATH if split == "practice" else GOLDEN_PATH
    questions = TypeAdapter(list[GoldenQuestion]).validate_json(path.read_bytes())
    return [question for question in questions if question.split == split]
