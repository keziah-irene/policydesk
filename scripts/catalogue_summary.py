"""Count the catalogue's documents per department and save the result as JSON.

Run from the project root: python scripts/catalogue_summary.py [settings file]
Paths in the settings file are relative to the project root.
"""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS = PROJECT_ROOT / "scripts" / "settings.json"
REQUIRED_SETTINGS = ["policy_path", "catalogue_path", "output_path"]
REQUIRED_COLUMNS = ["doc_id", "title", "department", "effective_date", "status", "file_path"]


def read_text(path: Path) -> str:
    """Return the contents of a UTF-8 text file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file not found")
    try:
        # utf-8-sig also accepts the invisible marker Excel adds to CSV files.
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: not a UTF-8 text file") from error


def load_settings(path: Path) -> dict[str, str]:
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


def load_catalogue(path: Path) -> list[dict[str, str]]:
    """Read the CSV catalogue as a list with one dictionary per row."""
    reader = csv.DictReader(read_text(path).splitlines())
    columns = reader.fieldnames or []
    missing = [name for name in REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")
    return list(reader)


def count_by_department(rows: list[dict[str, str]]) -> dict[str, int]:
    """Count documents per department, counting each doc_id only once."""
    counts: dict[str, int] = {}
    seen_ids = set()
    for row in rows:
        if row["doc_id"] in seen_ids:
            continue
        seen_ids.add(row["doc_id"])
        department = (row["department"] or "").strip() or "Unassigned"
        counts[department] = counts.get(department, 0) + 1
    return counts


def save_json(path: Path, data: dict[str, object]) -> None:
    """Write data as indented JSON, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run(settings_path: Path) -> Path:
    """Read the three inputs, save the summary and return its path."""
    settings = load_settings(settings_path)
    policy_text = read_text(PROJECT_ROOT / settings["policy_path"])
    rows = load_catalogue(PROJECT_ROOT / settings["catalogue_path"])
    counts = count_by_department(rows)

    output_path = PROJECT_ROOT / settings["output_path"]
    save_json(
        output_path,
        {
            "policy": {"path": settings["policy_path"], "words": len(policy_text.split())},
            "total_documents": sum(counts.values()),
            "documents_per_department": counts,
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
