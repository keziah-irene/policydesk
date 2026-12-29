"""Count the words in a text file."""

import sys
from pathlib import Path


def count_words(path: str | Path) -> int:
    """Return the number of whitespace-separated words in a UTF-8 text file."""
    with open(path, encoding="utf-8") as file:
        return sum(len(line.split()) for line in file)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python app/word_count.py <file>")
    print(count_words(sys.argv[1]))
