import asyncio
import re
import threading
import time
from collections import Counter
from pathlib import Path

import docx
import pytest
from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.config import PROJECT_ROOT
from app.documents import DocumentCatalogue
from app.models import Chunk, Document
from app.rag import chunk
from app.rag.chunk import (
    CATALOGUE_PATH,
    PARSE_LIMIT,
    chunk_catalogue,
    chunk_document,
    split_words,
)
from app.rag.parse import join_pdf_lines, parse_document, read_pdf_table

CATALOGUE = DocumentCatalogue.load(CATALOGUE_PATH)
CHUNKS = {item.chunk_id: item for item in asyncio.run(chunk_catalogue(CATALOGUE))}


def raw_words(path: Path) -> Counter[str]:
    """Count a file's words from its first section on, without using our parsers."""
    if path.suffix == ".pdf":
        text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    elif path.suffix == ".docx":
        texts = docx.Document(str(path)).element.body.iter(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
        )
        text = "\n".join(str(item.text) for item in texts)
    else:
        text = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser").get_text("\n")
    return Counter(re.findall(r"\w+", text[text.index("1. Purpose") :]))


@pytest.mark.parametrize("document", CATALOGUE.list(), ids=lambda document: document.doc_id)
def test_every_file_gives_the_same_clean_structure(document: Document) -> None:
    sections = parse_document(document)
    assert [int(section.heading.split(".")[0]) for section in sections] == list(
        range(1, len(sections) + 1)
    )
    is_pdf = document.file_path.endswith(".pdf")
    for section in sections:
        assert section.doc_id == document.doc_id
        assert section.text
        assert (section.page is not None) is is_pdf
        assert not re.search(r"<\w|&\w+;|[\x00-\x09\x0b-\x1f\x7f\uf0b7\ufffd]|  ", section.text)

    # Table rows repeat the column names, so there may be more words, but never fewer.
    parsed = Counter(
        re.findall(r"\w+", "\n".join(f"{item.heading}\n{item.text}" for item in sections))
    )
    assert raw_words(PROJECT_ROOT / document.file_path) - parsed == Counter()


@pytest.mark.parametrize(
    ("chunk_id", "text"),
    [
        ("leave-2026-002", "- Leave type: Annual leave; Days per year: 24 days; Carry-over: Up to"),
        ("it-security-002", "Class: Internal; Example: Team procedures; Sharing rule: Employees and"),
        ("parental-leave-002", "- Leave type: Secondary caregiver; Length: 6 weeks; Pay: Full pay"),
        ("international-travel-004", "Meals and incidentals: $75; Hotel limit per night: $200"),
        # Phrases that are split across two lines in the PDF.
        ("leave-2026-004", "HR-205 (Leave Carry-Over Request) by 15 December"),
        ("it-security-002", "Employees and approved contractors"),
    ],
)
def test_tables_and_wrapped_lines_are_readable(chunk_id: str, text: str) -> None:
    assert text in CHUNKS[chunk_id].text


def test_a_section_after_a_page_break_has_its_own_page() -> None:
    sections = parse_document(CATALOGUE.get("DOC-002"))
    assert [section.page for section in sections] == [1] * 6 + [2] * 2


def test_pdf_lines_become_paragraphs_bullets_and_table_rows() -> None:
    lines = [
        "1. Rules",
        "A long paragraph",
        "that wraps.",
        "\x7f   A bullet",
        "    that wraps.",
        "After the list.",
        " Name        Rule",
        "             upper",
        " First       lower",
        "The end.",
    ]
    assert join_pdf_lines(lines) == [
        "1. Rules",
        "A long paragraph that wraps.",
        "- A bullet that wraps.",
        "After the list.",
        "- Name: First; Rule: upper lower",
        "The end.",
    ]


def test_pdf_table_text_without_a_row_is_an_error() -> None:
    with pytest.raises(ValueError, match="without a row"):
        read_pdf_table([" Name        Rule", " First       one", "             extra"])


def test_a_file_with_the_wrong_document_id_is_rejected() -> None:
    wrong = CATALOGUE.get("DOC-002").model_copy(update={"doc_id": "DOC-001"})
    with pytest.raises(ValueError, match="expected document ID DOC-001"):
        parse_document(wrong)


def test_an_unsupported_file_type_is_rejected() -> None:
    text = CATALOGUE.get("DOC-002").model_copy(
        update={"file_path": "data/samples/leave_policy_2026.txt"}
    )
    with pytest.raises(ValueError, match="unsupported file type"):
        parse_document(text)


def test_all_policies_are_chunked_with_stable_ids_and_metadata() -> None:
    assert len(CHUNKS) == 88
    assert {item.doc_id for item in CHUNKS.values()} == {doc.doc_id for doc in CATALOGUE.list()}
    assert list(CHUNKS.values()) == asyncio.run(chunk_catalogue(CATALOGUE))

    item = CHUNKS["leave-2024-002"]
    document = CATALOGUE.get("DOC-001")
    assert (item.doc_id, item.section) == ("DOC-001", "2. Leave entitlement")
    assert (item.department, item.status) == ("Human Resources", "superseded")
    assert item.effective_date == document.effective_date
    assert item.text.startswith(f"{document.title}\n2. Leave entitlement\n")


def test_long_text_is_split_with_an_overlap() -> None:
    words = [f"w{number}" for number in range(700)]
    pieces = [piece.split() for piece in split_words(" ".join(words))]
    assert [len(piece) for piece in pieces] == [300, 300, 200]
    assert pieces[0][-50:] == pieces[1][:50]
    assert pieces[1][-50:] == pieces[2][:50]
    assert pieces[2][-1] == "w699"


@pytest.mark.parametrize(("count", "pieces"), [(1, 1), (300, 1), (301, 2), (550, 2), (551, 3)])
def test_no_piece_only_repeats_the_one_before(count: int, pieces: int) -> None:
    assert len(split_words(" ".join(["word"] * count))) == pieces


def test_splitting_keeps_line_breaks_and_checks_the_overlap() -> None:
    pieces = split_words("one\n- two\n- three", size=3, overlap=1)
    assert pieces == ["one\n- two", "two\n- three"]
    with pytest.raises(ValueError, match="overlap"):
        split_words("text", size=50, overlap=50)


def test_a_long_section_keeps_its_heading_in_every_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chunk, "split_words", lambda text: split_words(text, size=20, overlap=5))
    chunks = chunk_document(CATALOGUE.get("DOC-002"))
    entitlement = [item for item in chunks if item.section == "2. Leave entitlement"]
    assert len(entitlement) > 1
    assert all("\n2. Leave entitlement\n" in item.text for item in entitlement)
    assert [item.chunk_id for item in chunks[:3]] == [f"leave-2026-00{n}" for n in (1, 2, 3)]


def test_parsing_runs_in_a_few_worker_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()
    running = most = 0

    def slow_chunk(document: Document) -> list[Chunk]:
        nonlocal running, most
        assert threading.current_thread() is not threading.main_thread()
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.05)
        with lock:
            running -= 1
        return []

    monkeypatch.setattr("app.rag.chunk.chunk_document", slow_chunk)
    asyncio.run(chunk_catalogue(CATALOGUE))
    assert most == PARSE_LIMIT
