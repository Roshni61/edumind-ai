"""Vector store management for storing and querying document embeddings."""

from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import EMBED_MODEL, TOP_K

CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
COLLECTION_NAME = "edumind_docs"
COLLECTION_METADATA = {"hnsw:space": "cosine"}


def _raise_friendly_error(exc: Exception) -> RuntimeError:
    """Translate common Ollama connection or model errors into clear messages."""
    message = str(exc).lower()
    connection_hints = (
        "connection refused",
        "failed to connect",
        "could not connect",
        "connecterror",
        "11434",
        "actively refused",
    )
    if isinstance(exc, ConnectionError) or any(h in message for h in connection_hints):
        return RuntimeError(
            "Ollama is not running. Start Ollama and try again."
        )
    if "not found" in message and EMBED_MODEL.lower() in message:
        return RuntimeError(
            f"Embedding model '{EMBED_MODEL}' is not pulled in Ollama. "
            f"Run `ollama pull {EMBED_MODEL}` and try again."
        )
    return RuntimeError(f"Vector store error: {exc}")


def _get_vector_store() -> Chroma:
    """Create a persistent Chroma vector store backed by Ollama embeddings."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_metadata=COLLECTION_METADATA,
    )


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
    except RuntimeError:
        raise
    except Exception as exc:
        raise _raise_friendly_error(exc) from exc

    return len(chunks)


def search(question: str, filename: str | None = None, k: int = TOP_K) -> list[dict]:
    """Search indexed chunks by cosine distance, optionally scoped to a file.

    Returns a list of dicts with keys ``text``, ``page``, ``file``, and ``distance``.
    """
    filter_arg = {"file": filename} if filename else None
    try:
        store = _get_vector_store()
        results = store.similarity_search_with_score(
            question, k=k, filter=filter_arg
        )
    except RuntimeError:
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
    """Return sorted unique filenames currently stored in Chroma without calling Ollama."""
    if not CHROMA_DIR.exists():
        return []

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = {col.name for col in client.list_collections()}
    if COLLECTION_NAME not in existing:
        return []

    collection = client.get_collection(name=COLLECTION_NAME)
    data = collection.get(include=["metadatas"])
    filenames = {
        meta["file"]
        for meta in (data.get("metadatas") or [])
        if meta and meta.get("file")
    }
    return sorted(filenames)
