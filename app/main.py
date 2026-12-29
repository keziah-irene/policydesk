"""FastAPI application and routes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse

from app.answers import AnswerError
from app.config import PROJECT_ROOT, load_settings
from app.documents import DocumentCatalogue
from app.holidays import (
    HolidayServiceError,
    UnsupportedYearError,
    fetch_public_holidays,
)
from app.models import AskRequest, AskResponse, Document, Holiday

CATALOGUE_PATH = PROJECT_ROOT / "data" / "documents.csv"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Prepare shared resources. An error here stops the app from starting."""
    load_settings()
    app.state.catalogue = DocumentCatalogue.load(CATALOGUE_PATH)
    async with httpx.AsyncClient() as client:
        app.state.http_client = client
        yield


app = FastAPI(title="PolicyDesk", lifespan=lifespan)


@app.exception_handler(AnswerError)
def answer_error_response(request: Request, error: AnswerError) -> JSONResponse:
    """Return 502 with a clear message when Claude gives no usable answer."""
    return JSONResponse(status_code=502, content={"detail": str(error)})


def get_catalogue(request: Request) -> DocumentCatalogue:
    catalogue: DocumentCatalogue = request.app.state.catalogue
    return catalogue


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


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    """Return a fixed response until Claude is connected in Part B."""
    return AskResponse(
        answer="PolicyDesk cannot answer questions yet.", answered=False, citations=[]
    )
