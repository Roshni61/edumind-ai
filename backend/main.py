"""FastAPI backend for EduMind AI with Supabase Auth verification."""

from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict

import config
from core.chunker import chunk_pages
from core.pdf_reader import extract_pages
from core.rag import answer
from core.study import (
    extract_important_topics,
    generate_quiz,
    get_progress,
    submit_quiz,
)
from core.vector_store import _get_supabase_client, add_chunks, list_indexed_pdfs

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(title="EduMind AI API")

frontend_origin = config.FRONTEND_ORIGIN.strip().rstrip("/")
allowed_origins = (
    [frontend_origin] if frontend_origin and frontend_origin != "*" else []
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    """Payload for ``POST /ask`` (``user_id`` is always derived from the auth token)."""

    model_config = ConfigDict(extra="ignore")

    question: str
    filename: str | None = None


class TopicsRequest(BaseModel):
    """Payload for ``POST /topics`` (``user_id`` is always derived from the auth token)."""

    model_config = ConfigDict(extra="ignore")

    filename: str
    refresh: bool = False


class QuizRequest(BaseModel):
    """Payload for ``POST /quiz`` (``user_id`` is always derived from the auth token)."""

    model_config = ConfigDict(extra="ignore")

    topic: str
    count: Literal[5, 10] = 5
    filename: str | None = None


class SubmitQuizRequest(BaseModel):
    """Payload for ``POST /quiz/{quiz_id}/submit``."""

    model_config = ConfigDict(extra="ignore")

    answers: dict[str, int]


def _http_error_from_runtime(exc: RuntimeError) -> HTTPException:
    message = str(exc)
    if "rate limit" in message.lower():
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=message
        )
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=message)


def get_current_user_id(
    authorization: str | None = Header(default=None),
) -> str:
    """Verify the Supabase Auth bearer token and return its user ID."""
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = parts[1].strip()

    if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase backend credentials are not configured.",
        )

    try:
        client = _get_supabase_client()
        auth_resp = client.auth.get_user(token)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = getattr(auth_resp, "user", None)
    user_id = getattr(user, "id", None)
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return str(user_id)


@app.get("/health")
def health() -> dict:
    """Public health check endpoint."""
    return {"status": "ok"}


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Upload, extract, chunk, and index a PDF (max 10 MB) for the authenticated user."""
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )

    content_type = (file.content_type or "").lower().strip()
    if content_type and content_type != "application/pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )

    file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="File exceeds the 10 MB limit.",
        )
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        pages = extract_pages(file_bytes, filename)
        chunks = chunk_pages(pages)
        indexed = add_chunks(chunks, user_id=user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except RuntimeError as exc:
        raise _http_error_from_runtime(exc) from exc

    return {"filename": filename, "pages": len(pages), "chunks": indexed}


@app.get("/documents")
def get_documents(user_id: str = Depends(get_current_user_id)) -> dict:
    """List indexed PDF filenames for the authenticated user."""
    try:
        documents = list_indexed_pdfs(user_id=user_id)
    except RuntimeError as exc:
        raise _http_error_from_runtime(exc) from exc
    return {"documents": documents}


@app.post("/ask")
def ask_question(
    payload: AskRequest,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Answer a question from the authenticated user's indexed PDFs with citations."""
    try:
        result = answer(payload.question, payload.filename, user_id=user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except RuntimeError as exc:
        raise _http_error_from_runtime(exc) from exc

    return {"answer": result["answer"], "sources": result["sources"]}


@app.post("/topics")
def get_topics(
    payload: TopicsRequest,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Extract (or return cached) up to 10 important topics with page numbers."""
    try:
        return extract_important_topics(
            payload.filename, user_id=user_id, refresh=payload.refresh
        )
    except ValueError as exc:
        msg = str(exc)
        code = (
            status.HTTP_404_NOT_FOUND
            if "not found" in msg.lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=code, detail=msg) from exc
    except RuntimeError as exc:
        raise _http_error_from_runtime(exc) from exc


@app.post("/quiz")
def create_quiz(
    payload: QuizRequest,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Generate 5 or 10 MCQs; correct answers stay stored in Supabase only."""
    try:
        return generate_quiz(
            payload.topic,
            payload.count,
            payload.filename,
            user_id=user_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except RuntimeError as exc:
        raise _http_error_from_runtime(exc) from exc


@app.post("/quiz/{quiz_id}/submit")
def submit_quiz_attempt(
    quiz_id: str,
    payload: SubmitQuizRequest,
    user_id: str = Depends(get_current_user_id),
) -> dict:
    """Grade and record a single submission for a quiz owned by the authenticated user."""
    try:
        return submit_quiz(quiz_id, payload.answers, user_id=user_id)
    except ValueError as exc:
        msg = str(exc)
        lower = msg.lower()
        if "already been submitted" in lower:
            code = status.HTTP_409_CONFLICT
        elif "not found" in lower:
            code = status.HTTP_404_NOT_FOUND
        else:
            code = status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=msg) from exc
    except RuntimeError as exc:
        raise _http_error_from_runtime(exc) from exc


@app.get("/progress")
def read_progress(user_id: str = Depends(get_current_user_id)) -> dict:
    """Return quiz history, topic averages, and weak topics (< 60%) for the user."""
    try:
        return get_progress(user_id=user_id)
    except RuntimeError as exc:
        raise _http_error_from_runtime(exc) from exc
