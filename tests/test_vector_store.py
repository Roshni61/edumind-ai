"""Tests for core.vector_store."""

import hashlib
from types import SimpleNamespace

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

import config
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
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")

    def _fake_store():
        chroma_dir.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=vector_store.get_collection_name(),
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
    collection = client.get_collection(name=vector_store.get_collection_name())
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


def test_provider_uses_separate_collections_and_rebuild_clears(temp_chroma, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    ollama_col = vector_store.get_collection_name()
    vector_store.add_chunks(
        [{"id": "o_1_0", "file": "ollama.pdf", "page": 1, "text": "SQL join"}]
    )

    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    gemini_col = vector_store.get_collection_name()
    assert gemini_col != ollama_col
    assert "768" in gemini_col
    assert vector_store.list_indexed_pdfs() == []

    vector_store.add_chunks(
        [{"id": "g_1_0", "file": "gemini.pdf", "page": 1, "text": "Normalization"}]
    )
    assert vector_store.list_indexed_pdfs() == ["gemini.pdf"]
    assert vector_store.rebuild_collection() == gemini_col
    assert vector_store.list_indexed_pdfs() == []

    # Ollama collection remains untouched
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert vector_store.list_indexed_pdfs() == ["ollama.pdf"]


def test_gemini_embedding_2_uses_official_format_and_768_dims(monkeypatch):
    calls = []

    class _FakeModels:
        def embed_content(self, *, model, contents, config):
            calls.append((model, contents, config.output_dimensionality))
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1] * 768)]
            )

    class _FakeClient:
        def __init__(self, api_key):
            assert api_key == "test-key"
            self.models = _FakeModels()

    monkeypatch.setattr(vector_store.genai, "Client", _FakeClient)

    embedder = vector_store.GeminiEmbedding2(api_key="test-key")
    doc_vecs = embedder.embed_documents(["Doc one", "Doc two"])
    query_vec = embedder.embed_query("What is 2NF?")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 768
    assert len(query_vec) == 768
    assert calls == [
        ("gemini-embedding-2", "title: none | text: Doc one", 768),
        ("gemini-embedding-2", "title: none | text: Doc two", 768),
        ("gemini-embedding-2", "task: search result | query: What is 2NF?", 768),
    ]


def test_gemini_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        vector_store._get_embeddings()


def test_ollama_connection_error_gives_clear_message(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")

    class _DownStore:
        def add_documents(self, documents, ids):
            raise ConnectionError("Connection refused: http://localhost:11434")

    monkeypatch.setattr(vector_store, "_get_vector_store", lambda: _DownStore())

    with pytest.raises(RuntimeError, match="(?i)ollama is not running"):
        vector_store.add_chunks(
            [{"id": "x_1_0", "file": "a.pdf", "page": 1, "text": "hello"}]
        )


def test_rate_limit_error_gives_clear_message(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")

    class _LimitedStore:
        def add_documents(self, documents, ids):
            raise Exception("429 RESOURCE_EXHAUSTED: quota exceeded")

    monkeypatch.setattr(vector_store, "_get_vector_store", lambda: _LimitedStore())

    with pytest.raises(RuntimeError, match="(?i)rate limit"):
        vector_store.add_chunks(
            [{"id": "x_1_0", "file": "a.pdf", "page": 1, "text": "hello"}]
        )
