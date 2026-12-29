"""Count the catalogue's documents per department and save the result as JSON.

Run from the project root: python -m app.catalogue_summary [settings file]
Paths in the settings file are relative to the project root.
"""

import json
import sys
from pathlib import Path

from app.config import PROJECT_ROOT
from app.documents import DocumentCatalogue
from app.models import Document

DEFAULT_SETTINGS = PROJECT_ROOT / "data" / "summary_settings.json"
REQUIRED_SETTINGS = ["policy_path", "catalogue_path", "output_path"]


def read_text(path: Path) -> str:
    """Return the contents of a UTF-8 text file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file not found")
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: not a UTF-8 text file") from error


def load_summary_settings(path: Path) -> dict[str, str]:
    """Read the JSON settings file and check that every setting is present."""
    try:
        settings = json.loads(read_text(path))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path}: malformed JSON at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error

    if not isinstance(settings, dict):
        # The file content is wrong, not the caller's argument type.
        raise ValueError(f"{path}: expected a JSON object")  # noqa: TRY004
    for name in REQUIRED_SETTINGS:
        if not isinstance(settings.get(name), str) or not settings[name]:
            raise ValueError(f"{path}: missing or invalid setting '{name}'")
    return settings


def count_by_department(documents: list[Document]) -> dict[str, int]:
    """Count the documents in each department."""
    counts: dict[str, int] = {}
    for document in documents:
        counts[document.department] = counts.get(document.department, 0) + 1
    return counts


def save_json(path: Path, data: dict[str, object]) -> None:
    """Write data as indented JSON, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run(settings_path: Path) -> Path:
    """Read the three inputs, save the summary and return its path."""
    settings = load_summary_settings(settings_path)
    policy_text = read_text(PROJECT_ROOT / settings["policy_path"])
    documents = DocumentCatalogue.load(PROJECT_ROOT / settings["catalogue_path"]).list()

    output_path = PROJECT_ROOT / settings["output_path"]
    save_json(
        output_path,
        {
            "policy": {"path": settings["policy_path"], "words": len(policy_text.split())},
            "total_documents": len(documents),
            "documents_per_department": count_by_department(documents),
        },
    )
    return output_path


def main() -> None:
    settings_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SETTINGS
    try:
        output_path = run(settings_path)
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
