"""Vector store management backed by Supabase pgvector."""

import hashlib
from collections import defaultdict

from google import genai
from google.genai import types as genai_types
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from supabase import Client, create_client

import config

_RATE_LIMIT_HINTS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "rate limit",
    "too many requests",
    "quota",
)
_AUTH_ERROR_HINTS = (
    "api_key_invalid",
    "invalid api key",
    "unauthorized",
    "permission_denied",
    "401",
    "403",
)
_CONNECTION_HINTS = (
    "connection refused",
    "failed to connect",
    "could not connect",
    "connecterror",
    "11434",
    "actively refused",
)


class GeminiEmbedding2(Embeddings):
    """LangChain Embeddings wrapper for ``gemini-embedding-2`` at 768 dimensions.

    Uses Google's documented text-only asymmetric retrieval prefixes and embeds
    each document individually so ``gemini-embedding-2`` does not aggregate a
    batch list into a single vector.
    """

    def __init__(
        self,
        api_key: str,
        model: str = config.GEMINI_EMBED_MODEL,
        dimensions: int = config.GEMINI_EMBED_DIMENSIONS,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dimensions = dimensions

    def _embed_single(self, formatted_text: str) -> list[float]:
        response = self._client.models.embed_content(
            model=self._model,
            contents=formatted_text,
            config=genai_types.EmbedContentConfig(
                output_dimensionality=self._dimensions,
            ),
        )
        return list(response.embeddings[0].values)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(f"title: none | text: {text}") for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(f"task: search result | query: {text}")


def _raise_friendly_error(exc: Exception) -> RuntimeError:
    """Translate common Ollama, Gemini, and Supabase errors into clear messages."""
    message = str(exc).lower()
    if any(h in message for h in _RATE_LIMIT_HINTS):
        return RuntimeError(
            "API rate limit reached (quota exceeded). Please wait a moment and try again."
        )
    if config.LLM_PROVIDER == "gemini" and any(h in message for h in _AUTH_ERROR_HINTS):
        return RuntimeError(
            "Invalid or unauthorized GEMINI_API_KEY. Check your .env file or environment variables."
        )
    if isinstance(exc, ConnectionError) or any(h in message for h in _CONNECTION_HINTS):
        return RuntimeError("Ollama is not running. Start Ollama and try again.")
    if "not found" in message and config.EMBED_MODEL.lower() in message:
        return RuntimeError(
            f"Embedding model '{config.EMBED_MODEL}' is not pulled in Ollama. "
            f"Run `ollama pull {config.EMBED_MODEL}` and try again."
        )
    return RuntimeError(f"Vector store error: {exc}")


def _get_embeddings() -> Embeddings:
    """Build the embedding model for the configured ``LLM_PROVIDER``."""
    provider = config.LLM_PROVIDER
    if provider == "gemini":
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your environment or .env file."
            )
        return GeminiEmbedding2(
            api_key=config.GEMINI_API_KEY,
            model=config.GEMINI_EMBED_MODEL,
            dimensions=config.GEMINI_EMBED_DIMENSIONS,
        )
    if provider == "ollama":
        return OllamaEmbeddings(model=config.EMBED_MODEL)
    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Use 'ollama' or 'gemini'."
    )


def _get_supabase_client() -> Client:
    """Create a backend Supabase client using the service role key."""
    if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_KEY:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in your environment or .env file."
        )
    return create_client(config.SUPABASE_URL, config.SUPABASE_SERVICE_KEY)


def _get_user_id(user_id: str | None = None) -> str:
    """Return the active user ID, falling back to the fixed test user until login is added."""
    return (user_id or config.TEST_USER_ID).strip()


def _extract_content_hash(chunks: list[dict]) -> str:
    """Extract the deterministic file content hash from chunk IDs, or compute one."""
    first_id = str(chunks[0].get("id", ""))
    parts = first_id.rsplit("_", 2)
    if len(parts) == 3 and parts[0]:
        return parts[0]

    digest = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda item: (item["page"], item["id"])):
        digest.update(f"{chunk['page']}\0{chunk['text']}\n".encode("utf-8"))
    return digest.hexdigest()[:16]


def _validate_dimension(vector: list[float]) -> None:
    """Ensure embedding dimensionality matches Supabase ``vector(768)``."""
    expected = config.GEMINI_EMBED_DIMENSIONS
    if len(vector) != expected:
        raise RuntimeError(
            f"Expected {expected}-dimensional embeddings for Supabase pgvector, "
            f"got {len(vector)}. Set LLM_PROVIDER=gemini to use {config.GEMINI_EMBED_MODEL}."
        )


def add_chunks(chunks: list[dict], user_id: str | None = None) -> int:
    """Embed and upsert document chunks into Supabase without creating duplicates per user."""
    if not chunks:
        return 0

    uid = _get_user_id(user_id)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk["file"]].append(chunk)

    try:
        client = _get_supabase_client()
        embedder = _get_embeddings()

        for filename, file_chunks in grouped.items():
            content_hash = _extract_content_hash(file_chunks)
            doc_resp = (
                client.table("documents")
                .upsert(
                    {
                        "user_id": uid,
                        "filename": filename,
                        "content_hash": content_hash,
                    },
                    on_conflict="user_id,content_hash",
                )
                .execute()
            )
            document_id = doc_resp.data[0]["id"]

            texts = [c["text"] for c in file_chunks]
            vectors = embedder.embed_documents(texts)
            rows = []
            for chunk, vector in zip(file_chunks, vectors):
                _validate_dimension(vector)
                rows.append(
                    {
                        "document_id": document_id,
                        "chunk_id": chunk["id"],
                        "page": chunk["page"],
                        "text": chunk["text"],
                        "embedding": vector,
                    }
                )

            client.table("chunks").upsert(
                rows, on_conflict="document_id,chunk_id"
            ).execute()
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return len(chunks)


def search(
    question: str,
    filename: str | None = None,
    k: int | None = None,
    user_id: str | None = None,
) -> list[dict]:
    """Search indexed chunks via Supabase ``match_chunks`` RPC using cosine distance.

    Returns a list of dicts with keys ``text``, ``page``, ``file``, and ``distance``.
    """
    uid = _get_user_id(user_id)
    top_k = config.TOP_K if k is None else k

    try:
        client = _get_supabase_client()

        document_id = None
        if filename:
            doc_resp = (
                client.table("documents")
                .select("id")
                .eq("user_id", uid)
                .eq("filename", filename)
                .order("created_at", desc=True)
                .limit(1)
                .execute()
            )
            if not doc_resp.data:
                return []
            document_id = doc_resp.data[0]["id"]

        embedder = _get_embeddings()
        query_vector = embedder.embed_query(question)
        _validate_dimension(query_vector)

        rpc_resp = client.rpc(
            "match_chunks",
            {
                "query_embedding": query_vector,
                "match_count": top_k,
                "p_user_id": uid,
                "p_document_id": document_id,
            },
        ).execute()
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return [
        {
            "text": row["text"],
            "page": row["page"],
            "file": row["file"],
            "distance": float(row["distance"]),
        }
        for row in (rpc_resp.data or [])
    ]


def list_indexed_pdfs(user_id: str | None = None) -> list[str]:
    """Return sorted unique filenames indexed for the active user in Supabase."""
    if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_KEY:
        return []

    uid = _get_user_id(user_id)
    try:
        client = _get_supabase_client()
        resp = (
            client.table("documents")
            .select("filename")
            .eq("user_id", uid)
            .execute()
        )
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    filenames = {
        row["filename"]
        for row in (resp.data or [])
        if row and row.get("filename")
    }
    return sorted(filenames)


def get_document_id_and_chunks(
    filename: str, user_id: str | None = None
) -> tuple[str | None, list[dict]]:
    """Return ``(document_id, chunks)`` ordered by page for a user's document."""
    uid = _get_user_id(user_id)
    try:
        client = _get_supabase_client()
        doc_resp = (
            client.table("documents")
            .select("id")
            .eq("user_id", uid)
            .eq("filename", filename)
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if not doc_resp.data:
            return None, []
        document_id = str(doc_resp.data[0]["id"])

        chunk_resp = (
            client.table("chunks")
            .select("page,text")
            .eq("document_id", document_id)
            .order("page", desc=False)
            .execute()
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    chunks = [
        {"page": int(row["page"]), "text": str(row["text"])}
        for row in (chunk_resp.data or [])
        if row and row.get("text")
    ]
    return document_id, chunks


def get_cached_topics(document_id: str) -> list[dict] | None:
    """Fetch cached topics for a document from Supabase, or ``None`` if absent."""
    try:
        client = _get_supabase_client()
        resp = (
            client.table("document_topics")
            .select("topics")
            .eq("document_id", document_id)
            .limit(1)
            .execute()
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    if not resp.data:
        return None
    topics = resp.data[0].get("topics")
    return topics if isinstance(topics, list) else None


def save_cached_topics(document_id: str, topics: list[dict]) -> None:
    """Persist extracted topics for a document in Supabase cache."""
    try:
        client = _get_supabase_client()
        client.table("document_topics").upsert(
            {"document_id": document_id, "topics": topics},
            on_conflict="document_id",
        ).execute()
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc


def save_quiz(
    user_id: str | None,
    document_id: str | None,
    topic: str,
    questions: list[dict],
) -> str:
    """Persist generated quiz questions (including correct answers) in Supabase."""
    uid = _get_user_id(user_id)
    try:
        client = _get_supabase_client()
        resp = (
            client.table("quizzes")
            .insert(
                {
                    "user_id": uid,
                    "document_id": document_id,
                    "topic": topic,
                    "question_count": len(questions),
                    "questions": questions,
                }
            )
            .execute()
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return str(resp.data[0]["id"])


def get_quiz_for_user(quiz_id: str, user_id: str | None = None) -> dict | None:
    """Fetch a quiz owned by ``user_id`` (including stored correct answers)."""
    uid = _get_user_id(user_id)
    try:
        client = _get_supabase_client()
        resp = (
            client.table("quizzes")
            .select("id,user_id,document_id,topic,question_count,questions")
            .eq("id", quiz_id)
            .eq("user_id", uid)
            .limit(1)
            .execute()
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return resp.data[0] if resp.data else None


def get_attempt_for_quiz(quiz_id: str) -> dict | None:
    """Return an existing attempt row for ``quiz_id``, or ``None`` if not yet submitted."""
    try:
        client = _get_supabase_client()
        resp = (
            client.table("attempts")
            .select("id,quiz_id,topic,score,total,percentage,created_at")
            .eq("quiz_id", quiz_id)
            .limit(1)
            .execute()
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return resp.data[0] if resp.data else None


def save_attempt(
    quiz_id: str,
    user_id: str | None,
    topic: str,
    score: int,
    total: int,
    percentage: float,
    answers: dict[str, int],
) -> dict:
    """Persist a single graded attempt for a quiz in Supabase."""
    uid = _get_user_id(user_id)
    try:
        client = _get_supabase_client()
        resp = (
            client.table("attempts")
            .insert(
                {
                    "quiz_id": quiz_id,
                    "user_id": uid,
                    "topic": topic,
                    "score": score,
                    "total": total,
                    "percentage": percentage,
                    "answers": answers,
                }
            )
            .execute()
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        msg = str(exc).lower()
        if "23505" in msg or "duplicate key" in msg or "unique constraint" in msg:
            raise ValueError("This quiz has already been submitted.") from exc
        raise _raise_friendly_error(exc) from exc

    return resp.data[0]


def list_attempts(user_id: str | None = None) -> list[dict]:
    """Return all quiz attempts for ``user_id`` ordered newest first."""
    uid = _get_user_id(user_id)
    try:
        client = _get_supabase_client()
        resp = (
            client.table("attempts")
            .select("id,quiz_id,topic,score,total,percentage,created_at")
            .eq("user_id", uid)
            .order("created_at", desc=True)
            .execute()
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return list(resp.data or [])
