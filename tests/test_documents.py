from datetime import date
from pathlib import Path

import pytest

from app.config import PROJECT_ROOT
from app.documents import DocumentCatalogue

HEADER = "doc_id,title,department,effective_date,status,file_path\n"


@pytest.fixture
def catalogue() -> DocumentCatalogue:
    return DocumentCatalogue.load(PROJECT_ROOT / "data" / "documents.csv")


def write_csv(folder: Path, content: str) -> Path:
    path = folder / "bad.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_real_catalogue_has_12_clean_records(catalogue: DocumentCatalogue) -> None:
    documents = catalogue.list()
    assert [doc.doc_id for doc in documents] == [f"DOC-{n:03}" for n in range(1, 13)]
    assert all((PROJECT_ROOT / doc.file_path).is_file() for doc in documents)


def test_missing_department_becomes_unassigned(catalogue: DocumentCatalogue) -> None:
    assert [doc.doc_id for doc in catalogue.filter_by_department("Unassigned")] == ["DOC-006"]


@pytest.mark.parametrize(
    ("doc_id", "expected"),
    [
        ("DOC-007", date(2025, 2, 1)),  # 2025-02-01
        ("DOC-003", date(2025, 4, 15)),  # 15/04/2025
        ("DOC-009", date(2025, 10, 1)),  # 1 October 2025
        ("DOC-005", date(2025, 3, 15)),  # Mar 15, 2025
    ],
)
def test_each_date_format_is_standardised(
    catalogue: DocumentCatalogue, doc_id: str, expected: date
) -> None:
    dates = {doc.doc_id: doc.effective_date for doc in catalogue.list()}
    assert dates[doc_id] == expected


def test_slash_dates_are_day_first(tmp_path: Path) -> None:
    path = write_csv(tmp_path, HEADER + "A,Title,HR,03/04/2025,current,a.pdf\n")
    assert DocumentCatalogue.load(path).list()[0].effective_date == date(2025, 4, 3)


def test_filter_ignores_case_and_handles_unknown(catalogue: DocumentCatalogue) -> None:
    assert len(catalogue.filter_by_department(" finance ")) == 4
    assert catalogue.filter_by_department("Legal") == []


def test_changing_the_returned_list_does_not_change_the_catalogue(
    catalogue: DocumentCatalogue,
) -> None:
    catalogue.list().clear()
    assert len(catalogue.list()) == 12


def test_missing_catalogue_names_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"absent\.csv: file not found"):
        DocumentCatalogue.load(tmp_path / "absent.csv")


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        ("", "cannot read CSV"),
        ("doc_id,title,effective_date,status,file_path\n", r"missing column\(s\): department"),
        (HEADER + "A,Title,HR,soon,current,a.pdf\n", "A: unrecognised date 'soon'"),
        (HEADER + "A,Title,HR,2025-01-01,draft,a.pdf\n", "invalid status"),
        (
            HEADER + "A,Old,HR,2025-01-01,current,a.pdf\nA,New,HR,2025-01-01,current,a.pdf\n",
            "A: repeated with different details",
        ),
    ],
    ids=["empty", "missing_column", "bad_date", "bad_status", "conflicting_ids"],
)
def test_bad_catalogue_names_file_and_problem(tmp_path: Path, content: str, problem: str) -> None:
    with pytest.raises(ValueError, match=rf"bad\.csv: {problem}"):
        DocumentCatalogue.load(write_csv(tmp_path, content))
