"""Load and clean the document catalogue."""

from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from app.models import Document

REQUIRED_COLUMNS = ["doc_id", "title", "department", "effective_date", "status", "file_path"]
UNASSIGNED = "Unassigned"
# Slash dates are day first. Any other format is rejected instead of guessed.
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d %B %Y", "%b %d, %Y"]

# Needed because DocumentCatalogue has a method called "list".
DocumentList = list[Document]


def read_catalogue(path: Path) -> pd.DataFrame:
    """Read the CSV as text and check that the required columns exist."""
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file not found")
    try:
        # keep_default_na=False leaves blanks as "" and keeps text such as "NA".
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except ValueError as error:  # includes pandas parsing and decoding errors
        raise ValueError(f"{path}: cannot read CSV: {error}") from error

    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s): {', '.join(missing)}")
    return frame[REQUIRED_COLUMNS]


def parse_dates(values: pd.Series) -> pd.Series:
    """Convert text dates in any accepted format. Unreadable dates become NaT."""
    parsed = pd.to_datetime(values, format=DATE_FORMATS[0], errors="coerce")
    for date_format in DATE_FORMATS[1:]:
        parsed = parsed.fillna(pd.to_datetime(values, format=date_format, errors="coerce"))
    return parsed


def clean_catalogue(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows, fill missing departments and standardise dates."""
    cleaned = frame.apply(lambda column: column.str.strip())
    cleaned["department"] = cleaned["department"].replace("", UNASSIGNED)

    dates = parse_dates(cleaned["effective_date"])
    if dates.isna().any():
        bad = cleaned[dates.isna()].iloc[0]
        raise ValueError(f"{bad['doc_id']}: unrecognised date '{bad['effective_date']}'")
    cleaned["effective_date"] = dates.dt.date

    cleaned = cleaned.drop_duplicates()
    repeated = cleaned.loc[cleaned["doc_id"].duplicated(), "doc_id"]
    if not repeated.empty:
        raise ValueError(f"{repeated.iloc[0]}: repeated with different details")
    return cleaned


class DocumentCatalogue:
    """The cleaned document records."""

    def __init__(self, documents: DocumentList) -> None:
        self._documents = documents

    @classmethod
    def load(cls, path: Path) -> "DocumentCatalogue":
        """Read, clean and validate the catalogue."""
        frame = read_catalogue(path)
        try:
            records = clean_catalogue(frame).to_dict(orient="records")
            return cls([Document.model_validate(record) for record in records])
        except ValidationError as error:
            first = error.errors()[0]
            raise ValueError(f"{path}: invalid {first['loc'][0]}: {first['msg']}") from error
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

    def get(self, doc_id: str) -> Document:
        """Return one document, or raise KeyError if it is not in the catalogue."""
        for doc in self._documents:
            if doc.doc_id == doc_id:
                return doc
        raise KeyError(doc_id)

    def list(self) -> DocumentList:
        """Return every document."""
        return self._documents.copy()

    def filter_by_department(self, department: str) -> DocumentList:
        """Return a department's documents, ignoring case and outer spaces."""
        wanted = department.strip().casefold()
        return [doc for doc in self._documents if doc.department.casefold() == wanted]
