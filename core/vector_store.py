"""Vector store management for storing and querying document embeddings."""

from pathlib import Path

import chromadb
from google import genai
from google.genai import types as genai_types
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

import config

CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
COLLECTION_METADATA = {"hnsw:space": "cosine"}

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


def get_collection_name() -> str:
    """Return a provider-specific Chroma collection name to prevent mixing incompatible vectors."""
    provider = config.LLM_PROVIDER
    if provider == "gemini":
        return f"edumind_docs_gemini_{config.GEMINI_EMBED_DIMENSIONS}"
    if provider == "ollama":
        return "edumind_docs_ollama"
    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Use 'ollama' or 'gemini'."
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
    """Translate common Ollama and Gemini errors into clear user-facing messages."""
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


def _get_vector_store() -> Chroma:
    """Create a persistent Chroma vector store backed by the active embedding provider."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=get_collection_name(),
        embedding_function=_get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        collection_metadata=COLLECTION_METADATA,
    )


def rebuild_collection() -> str:
    """Delete and reset the active provider's Chroma collection cleanly."""
    collection_name = get_collection_name()
    if CHROMA_DIR.exists():
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        existing = {col.name for col in client.list_collections()}
        if collection_name in existing:
            client.delete_collection(name=collection_name)
    return collection_name


def add_chunks(chunks: list[dict]) -> int:
    """Embed and upsert document chunks into Chroma using deterministic chunk IDs.

    Re-uploading the same chunks replaces existing entries with matching IDs
    instead of creating duplicates.
    """
    if not chunks:
        return 0

    documents = [
        Document(
            page_content=chunk["text"],
            metadata={"file": chunk["file"], "page": chunk["page"]},
        )
        for chunk in chunks
    ]
    ids = [chunk["id"] for chunk in chunks]

    try:
        store = _get_vector_store()
        store.add_documents(documents=documents, ids=ids)
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return len(chunks)


def search(
    question: str, filename: str | None = None, k: int | None = None
) -> list[dict]:
    """Search indexed chunks by cosine distance, optionally scoped to a file.

    Returns a list of dicts with keys ``text``, ``page``, ``file``, and ``distance``.
    """
    top_k = config.TOP_K if k is None else k
    filter_arg = {"file": filename} if filename else None
    try:
        store = _get_vector_store()
        results = store.similarity_search_with_score(
            question, k=top_k, filter=filter_arg
        )
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return [
        {
            "text": doc.page_content,
            "page": doc.metadata.get("page"),
            "file": doc.metadata.get("file"),
            "distance": float(score),
        }
        for doc, score in results
    ]


def list_indexed_pdfs() -> list[str]:
    """Return sorted unique filenames in the active collection without calling any model API."""
    if not CHROMA_DIR.exists():
        return []

    collection_name = get_collection_name()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = {col.name for col in client.list_collections()}
    if collection_name not in existing:
        return []

    collection = client.get_collection(name=collection_name)
    data = collection.get(include=["metadatas"])
    filenames = {
        meta["file"]
        for meta in (data.get("metadatas") or [])
        if meta and meta.get("file")
    }
    return sorted(filenames)
