"""Read PDF, DOCX and HTML policies into the same list of sections."""

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import docx
from bs4 import BeautifulSoup
from docx.table import Table
from pypdf import PdfReader

from app.config import PROJECT_ROOT
from app.models import Document, Section

# A line of policy text and the page it is on.
Line = tuple[str, int | None]

HEADING = re.compile(r"\d+\. \S")
DOCUMENT_ID = re.compile(r"Document ID: (\S+)")
# pypdf reads the bullet symbol in these files as one of these characters.
PDF_BULLET = re.compile(r"[\x7f\uf0b7\u2022]\s*")
PDF_CELL = re.compile(r"\S+(?: \S+)*")  # cells are separated by two or more spaces


def parse_document(document: Document) -> list[Section]:
    """Return a policy's sections, after checking that the file is the right one."""
    path = PROJECT_ROOT / document.file_path
    readers = {".pdf": read_pdf, ".docx": read_docx, ".html": read_html}
    if path.suffix not in readers:
        raise ValueError(f"{path}: unsupported file type")

    lines = list(readers[path.suffix](path))
    found = DOCUMENT_ID.search("\n".join(text for text, _ in lines))
    if found is None or found[1] != document.doc_id:
        raise ValueError(f"{path}: expected document ID {document.doc_id}")
    sections = split_sections(document.doc_id, lines)
    if not sections:
        raise ValueError(f"{path}: no numbered sections found")
    return sections


def split_sections(doc_id: str, lines: Iterable[Line]) -> list[Section]:
    """Group lines under their numbered heading.

    Lines before the first heading are left out, because the catalogue holds those details.
    """
    groups: list[tuple[str, int | None, list[str]]] = []
    for text, page in lines:
        if HEADING.match(text):
            groups.append((text, page, []))
        elif groups:
            groups[-1][2].append(text)
    return [Section(doc_id, heading, "\n".join(body), page) for heading, page, body in groups]


def format_table(rows: list[list[str]]) -> list[str]:
    """Write each row with its column names, so it makes sense without the rest of the table."""
    header, *body = rows
    return [
        "- " + "; ".join(f"{name}: {cell}" for name, cell in zip(header, row, strict=True))
        for row in body
    ]


def read_docx(path: Path) -> Iterator[Line]:
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            rows = [[clean(cell.text) for cell in row.cells] for row in block.rows]
            for line in format_table(rows):
                yield line, None
        elif text := clean(block.text):
            style = block.style.name if block.style else None
            yield (f"- {text}" if style == "List Bullet" else text), None


def read_html(path: Path) -> Iterator[Line]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup.find_all(["h1", "h2", "h3", "p", "li", "table"]):
        if tag.name == "table":
            rows = [
                [clean(cell.get_text(" ")) for cell in row.find_all(["th", "td"])]
                for row in tag.find_all("tr")
            ]
            for line in format_table(rows):
                yield line, None
        elif not tag.find_parent("table") and (text := clean(tag.get_text(" "))):
            yield (f"- {text}" if tag.name == "li" else text), None


def read_pdf(path: Path) -> Iterator[Line]:
    for number, page in enumerate(PdfReader(path).pages, start=1):
        # Layout mode keeps the spaces between table columns.
        for line in join_pdf_lines(page.extract_text(extraction_mode="layout").splitlines()):
            yield line, number


def join_pdf_lines(lines: list[str]) -> list[str]:
    """Rebuild paragraphs, bullets and tables from the lines on a page."""
    result: list[str] = []
    table: list[str] = []
    can_continue = False  # whether the next line may belong to the last paragraph or bullet
    for line in [*lines, ""]:
        indented = line.startswith(" ") and bool(line.strip())
        if indented and (table or len(PDF_CELL.findall(line)) > 1):
            table.append(line)
            continue
        if table:
            result += format_table(read_pdf_table(table))
            table = []
            can_continue = False

        text = clean(line)
        if not text:
            can_continue = False
        elif PDF_BULLET.match(text):
            result.append("- " + PDF_BULLET.sub("", text, count=1))
            can_continue = True
        elif HEADING.match(text):
            result.append(text)
            can_continue = False
        elif can_continue and (indented or not result[-1].startswith("- ")):
            result[-1] += f" {text}"
        else:
            result.append(text)
            can_continue = True
    return result


def read_pdf_table(lines: list[str]) -> list[list[str]]:
    """Split table lines into cells, using the position of each column's name."""
    header = list(PDF_CELL.finditer(lines[0]))
    starts = [cell.start() for cell in header]
    rows = [[cell[0] for cell in header]]
    row = [""] * len(starts)
    for line in lines[1:]:
        for cell in PDF_CELL.finditer(line):
            column = min(range(len(starts)), key=lambda i: abs(starts[i] - cell.start()))
            row[column] = f"{row[column]} {cell[0]}".strip()
        # The upper lines of a tall cell come first, so the row ends when its name appears.
        if row[0]:
            rows.append(row)
            row = [""] * len(starts)
    if any(row):
        raise ValueError(f"table text without a row: {row}")
    return rows


def clean(text: str) -> str:
    """Replace line breaks and repeated spaces with single spaces."""
    return " ".join(text.split())
