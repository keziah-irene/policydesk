from pathlib import Path

import pytest

from app.word_count import count_words


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        (" \n\t\n", 0),
        ("one two  three\nfour\n", 4),
    ],
    ids=["empty", "whitespace_only", "multiple_lines"],
)
def test_count_words(tmp_path: Path, text: str, expected: int) -> None:
    file = tmp_path / "sample.txt"
    file.write_text(text, encoding="utf-8")
    assert count_words(file) == expected
