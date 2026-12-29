"""Split parsed policies into chunks for search.

Run from the project root to read the chunks: python -m app.rag.chunk [doc_id]
"""

import asyncio
import re
import sys
from pathlib import Path

from app.config import PROJECT_ROOT
from app.documents import DocumentCatalogue
from app.models import Chunk, Document
from app.rag.parse import parse_document

CATALOGUE_PATH = PROJECT_ROOT / "data" / "documents.csv"
CHUNK_WORDS = 300
OVERLAP_WORDS = 50
# Most policies parsed at the same time.
PARSE_LIMIT = 4


def split_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into pieces of up to `size` words that repeat `overlap` words.

    Line breaks are kept, so lists and tables stay readable.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    words = re.findall(r"\S+\s*", text)
    pieces = []
    start = 0
    while True:
        pieces.append("".join(words[start : start + size]).strip())
        if start + size >= len(words):
            return pieces
        start += size - overlap


def id_prefix(file_path: str) -> str:
    """Turn data/raw/leave_policy_2026.pdf into leave-2026."""
    return "-".join(part for part in Path(file_path).stem.split("_") if part != "policy")


def chunk_document(document: Document) -> list[Chunk]:
    """Split one policy by section, then split any long section by size.

    IDs are numbered in document order, so they stay the same until the policy changes.
    """
    pieces = [
        (section.heading, piece)
        for section in parse_document(document)
        for piece in split_words(section.text)
    ]
    return [
        Chunk(
            chunk_id=f"{id_prefix(document.file_path)}-{number:03}",
            doc_id=document.doc_id,
            section=heading,
            # The title and heading tell apart similar text, such as the two leave policies.
            text=f"{document.title}\n{heading}\n{piece}",
            department=document.department,
            status=document.status,
            effective_date=document.effective_date,
        )
        for number, (heading, piece) in enumerate(pieces, start=1)
    ]


async def chunk_catalogue(catalogue: DocumentCatalogue) -> list[Chunk]:
    """Chunk every policy in the catalogue, a few at a time, in catalogue order."""
    limit = asyncio.Semaphore(PARSE_LIMIT)

    async def chunk_one(document: Document) -> list[Chunk]:
        async with limit:
            # Parsing blocks, so it runs in a worker thread.
            return await asyncio.to_thread(chunk_document, document)

    groups = await asyncio.gather(*map(chunk_one, catalogue.list()))
    chunks = [chunk for group in groups for chunk in group]
    ids = [chunk.chunk_id for chunk in chunks]
    repeated = {chunk_id for chunk_id in ids if ids.count(chunk_id) > 1}
    if repeated:
        raise ValueError(f"repeated chunk IDs: {', '.join(sorted(repeated))}")
    return chunks


def main() -> None:
    catalogue = DocumentCatalogue.load(CATALOGUE_PATH)
    chunks = asyncio.run(chunk_catalogue(catalogue))
    if len(sys.argv) > 1:
        chunks = [chunk for chunk in chunks if chunk.doc_id == sys.argv[1]]
        if not chunks:
            sys.exit(f"No document with ID {sys.argv[1]}")
    for chunk in chunks:
        print(f"[{chunk.chunk_id}] {chunk.department}, {chunk.status}, {chunk.effective_date}")
        print(f"{chunk.text}\n")
    documents = len({chunk.doc_id for chunk in chunks})
    longest = max(len(chunk.text.split()) for chunk in chunks)
    print(f"{len(chunks)} chunks from {documents} documents, longest {longest} words")


if __name__ == "__main__":
    main()
