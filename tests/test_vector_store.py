"""Tests for core.vector_store."""

import hashlib

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from core import vector_store


class _KeywordEmbeddings(Embeddings):
    """Deterministic lightweight embeddings for offline testing."""

    _KEYWORDS = ("normalization", "bcnf", "sql", "join", "transaction", "acid")

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [float(lower.count(word)) for word in self._KEYWORDS]
        if not any(vec):
            digest = hashlib.sha256(lower.encode("utf-8")).digest()
            vec = [digest[i] / 255.0 for i in range(len(self._KEYWORDS))]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def temp_chroma(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setattr(vector_store, "CHROMA_DIR", chroma_dir)

    def _fake_store():
        chroma_dir.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=vector_store.COLLECTION_NAME,
            embedding_function=_KeywordEmbeddings(),
            persist_directory=str(chroma_dir),
            collection_metadata=vector_store.COLLECTION_METADATA,
        )

    monkeypatch.setattr(vector_store, "_get_vector_store", _fake_store)
    return chroma_dir


def test_reindexing_same_chunks_creates_no_duplicates(temp_chroma):
    chunks = [
        {
            "id": "abc_1_0",
            "file": "dbms.pdf",
            "page": 1,
            "text": "SQL join operations combine rows from tables.",
        },
        {
            "id": "abc_2_0",
            "file": "dbms.pdf",
            "page": 2,
            "text": "Normalization and BCNF remove update anomalies.",
        },
    ]

    assert vector_store.add_chunks(chunks) == 2
    assert vector_store.add_chunks(chunks) == 2

    client = chromadb.PersistentClient(path=str(temp_chroma))
    collection = client.get_collection(name=vector_store.COLLECTION_NAME)
    assert collection.count() == 2
    assert collection.metadata["hnsw:space"] == "cosine"
    assert vector_store.list_indexed_pdfs() == ["dbms.pdf"]


def test_search_returns_expected_fields_and_filters_by_filename(temp_chroma):
    vector_store.add_chunks(
        [
            {
                "id": "d1_1_0",
                "file": "dbms.pdf",
                "page": 1,
                "text": "SQL join basics.",
            },
            {
                "id": "d1_5_0",
                "file": "dbms.pdf",
                "page": 5,
                "text": "Normalization reduces redundancy using BCNF normalization.",
            },
            {
                "id": "o1_1_0",
                "file": "os.pdf",
                "page": 1,
                "text": "Normalization in signal processing.",
            },
        ]
    )

    results = vector_store.search("normalization", "dbms.pdf", k=2)

    assert len(results) == 2
    assert all(set(r.keys()) == {"text", "page", "file", "distance"} for r in results)
    assert all(r["file"] == "dbms.pdf" for r in results)
    assert results[0]["page"] == 5
    assert isinstance(results[0]["distance"], float)


def test_list_indexed_pdfs_empty_when_no_store(temp_chroma):
    assert vector_store.list_indexed_pdfs() == []


def test_ollama_connection_error_gives_clear_message(monkeypatch):
    class _DownStore:
        def add_documents(self, documents, ids):
            raise ConnectionError("Connection refused: http://localhost:11434")

    monkeypatch.setattr(vector_store, "_get_vector_store", lambda: _DownStore())

    with pytest.raises(RuntimeError, match="(?i)ollama is not running"):
        vector_store.add_chunks(
            [{"id": "x_1_0", "file": "a.pdf", "page": 1, "text": "hello"}]
        )
