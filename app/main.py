"""FastAPI application and routes."""

import json
import logging
from collections.abc import AsyncIterator, Iterable, Iterator
from contextlib import asynccontextmanager
from itertools import chain
from typing import Annotated, Any

import httpx
from anthropic import APIError
from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.answers import AnswerError, answer_question
from app.config import PROJECT_ROOT, load_settings
from app.conversation import stream_answer
from app.documents import DocumentCatalogue
from app.holidays import (
    HolidayServiceError,
    UnsupportedYearError,
    fetch_public_holidays,
)
from app.llm import RequestTooLargeError, api_error_message
from app.models import AskRequest, AskResponse, ChatRequest, Chunk, Document, Holiday

CATALOGUE_PATH = PROJECT_ROOT / "data" / "documents.csv"
# The only policy Claude is given until retrieval is built in Part C.
SAMPLE_POLICY_PATH = PROJECT_ROOT / "data" / "samples" / "leave_policy_2026.txt"
SAMPLE_DOC_ID = "DOC-002"
CLAUDE_ERRORS: dict[int | str, dict[str, Any]] = {
    413: {"description": "The request is over the token limit"},
    502: {"description": "Claude gave no usable answer"},
}


def load_sample_chunks(catalogue: DocumentCatalogue) -> list[Chunk]:
    """Return the sample leave policy as a single chunk."""
    document = catalogue.get(SAMPLE_DOC_ID)
    return [
        Chunk(
            chunk_id=f"{SAMPLE_DOC_ID}-1",
            doc_id=SAMPLE_DOC_ID,
            section="Whole policy",
            text=SAMPLE_POLICY_PATH.read_text(encoding="utf-8"),
            department=document.department,
            status=document.status,
            effective_date=document.effective_date,
        )
    ]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prepare shared resources. An error here stops the app from starting."""
    # Uvicorn does not show the app's own info messages, such as the cost of each call.
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(logging.INFO)
    load_settings()
    app.state.catalogue = DocumentCatalogue.load(CATALOGUE_PATH)
    app.state.chunks = load_sample_chunks(app.state.catalogue)
    async with httpx.AsyncClient() as client:
        app.state.http_client = client
        yield


app = FastAPI(title="PolicyDesk", lifespan=lifespan)


@app.exception_handler(AnswerError)
def answer_error_response(request: Request, error: AnswerError) -> JSONResponse:
    """Return 502 with a clear message when Claude gives no usable answer."""
    return JSONResponse(status_code=502, content={"detail": str(error)})


@app.exception_handler(APIError)
def api_error_response(request: Request, error: APIError) -> JSONResponse:
    """Return 502 when the call to Claude itself fails."""
    return JSONResponse(status_code=502, content={"detail": api_error_message(error)})


@app.exception_handler(RequestTooLargeError)
def too_large_response(request: Request, error: RequestTooLargeError) -> JSONResponse:
    """Return 413 when a request is over the token limit."""
    return JSONResponse(status_code=413, content={"detail": str(error)})


def get_catalogue(request: Request) -> DocumentCatalogue:
    catalogue: DocumentCatalogue = request.app.state.catalogue
    return catalogue


def get_chunks(request: Request) -> list[Chunk]:
    chunks: list[Chunk] = request.app.state.chunks
    return chunks


def get_http_client(request: Request) -> httpx.AsyncClient:
    client: httpx.AsyncClient = request.app.state.http_client
    return client


@app.get("/health")
def health() -> dict[str, str]:
    """Confirm that the service is running."""
    return {"status": "ok"}


@app.get("/documents", responses={404: {"description": "Unknown department"}})
def list_documents(
    catalogue: Annotated[DocumentCatalogue, Depends(get_catalogue)],
    department: str | None = None,
) -> list[Document]:
    """List the policy documents, optionally for one department."""
    if department is None:
        return catalogue.list()
    documents = catalogue.filter_by_department(department)
    if not documents:
        raise HTTPException(status_code=404, detail=f"Unknown department: {department}")
    return documents


@app.get(
    "/holidays/{country}/{year}",
    responses={502: {"description": "The holiday API failed or has no data"}},
)
async def list_holidays(
    client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    country: Annotated[str, Path(pattern="^[A-Za-z]{2}$", description="Two-letter country code")],
    year: Annotated[int, Path(ge=1900, le=2100)],
) -> list[Holiday]:
    """List a country's public holidays for one year."""
    try:
        return await fetch_public_holidays(client, country, year)
    except UnsupportedYearError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except HolidayServiceError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.post("/ask", responses=CLAUDE_ERRORS)
def ask(
    request: AskRequest,
    chunks: Annotated[list[Chunk], Depends(get_chunks)],
    catalogue: Annotated[DocumentCatalogue, Depends(get_catalogue)],
) -> AskResponse:
    """Answer one question, with citations.

    Until retrieval is built, only the leave policy is used and the filters have no effect.
    """
    return answer_question(request.question, chunks, catalogue)


@app.post(
    "/ask/stream",
    response_class=StreamingResponse,
    responses=CLAUDE_ERRORS,
)
def ask_stream(
    request: ChatRequest, chunks: Annotated[list[Chunk], Depends(get_chunks)]
) -> StreamingResponse:
    """Answer the last question in a conversation, streaming the text as it arrives.

    Sends server-sent events: "text" for each piece, then "done", or "error" if it fails partway.
    """
    texts = stream_answer(request.messages, chunks)
    # Wait for the first piece, so a failure before it can still return a 502.
    first = next(texts)
    return StreamingResponse(
        stream_events(chain([first], texts)), media_type="text/event-stream"
    )


def stream_events(texts: Iterable[str]) -> Iterator[str]:
    """Turn pieces of text into server-sent events."""
    try:
        for text in texts:
            yield format_event("text", {"text": text})
        yield format_event("done", {})
    except AnswerError as error:
        yield format_event("error", {"detail": str(error)})
    except APIError as error:
        yield format_event("error", {"detail": api_error_message(error)})


def format_event(name: str, data: dict[str, str]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"
