"""Tests for Supabase-backed core.vector_store and schema.sql."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import Embeddings

import config
from core import vector_store


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - (dot / (na * nb))


class _FakeEmbedder768(Embeddings):
    """Deterministic 768-dim embeddings for offline Supabase tests."""

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [0.0] * 768
        vec[0] = float(lower.count("normalization")) + 0.01
        vec[1] = float(lower.count("sql")) + 0.01
        vec[2] = float(lower.count("2nf")) + 0.01
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _FakeTableQuery:
    def __init__(self, store: "_FakeSupabaseClient", table: str):
        self._store = store
        self._table = table
        self._action = None
        self._payload = None
        self._filters: list[tuple[str, object]] = []
        self._limit = None

    def upsert(self, payload, on_conflict=None):
        self._action = "upsert"
        self._payload = payload
        return self

    def select(self, columns="*"):
        self._action = "select"
        return self

    def eq(self, column, value):
        self._filters.append((column, value))
        return self

    def order(self, column, desc=False):
        return self

    def limit(self, count):
        self._limit = count
        return self

    def execute(self):
        if self._table == "documents":
            if self._action == "upsert":
                key = (self._payload["user_id"], self._payload["content_hash"])
                if key not in self._store.documents_by_key:
                    doc_id = f"doc-{len(self._store.documents_by_key) + 1}"
                    self._store.documents_by_key[key] = {
                        "id": doc_id,
                        **self._payload,
                    }
                else:
                    self._store.documents_by_key[key]["filename"] = self._payload[
                        "filename"
                    ]
                return SimpleNamespace(data=[self._store.documents_by_key[key]])

            rows = list(self._store.documents_by_key.values())
            for col, val in self._filters:
                rows = [r for r in rows if r.get(col) == val]
            if self._limit is not None:
                rows = rows[: self._limit]
            return SimpleNamespace(data=rows)

        if self._table == "chunks" and self._action == "upsert":
            for row in self._payload:
                key = (row["document_id"], row["chunk_id"])
                self._store.chunks_by_key[key] = row
            return SimpleNamespace(data=self._payload)

        return SimpleNamespace(data=[])


class _FakeRpcCall:
    def __init__(self, store: "_FakeSupabaseClient", fn_name: str, params: dict):
        self._store = store
        self._fn_name = fn_name
        self._params = params

    def execute(self):
        assert self._fn_name == "match_chunks"
        self._store.last_rpc_params = self._params
        docs_by_id = {d["id"]: d for d in self._store.documents_by_key.values()}
        matches = []
        for chunk in self._store.chunks_by_key.values():
            doc = docs_by_id[chunk["document_id"]]
            if doc["user_id"] != self._params["p_user_id"]:
                continue
            if (
                self._params["p_document_id"] is not None
                and chunk["document_id"] != self._params["p_document_id"]
            ):
                continue
            matches.append(
                {
                    "id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "file": doc["filename"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "distance": _cosine_distance(
                        chunk["embedding"], self._params["query_embedding"]
                    ),
                }
            )
        matches.sort(key=lambda r: r["distance"])
        return SimpleNamespace(data=matches[: self._params["match_count"]])


class _FakeSupabaseClient:
    def __init__(self):
        self.documents_by_key: dict[tuple[str, str], dict] = {}
        self.chunks_by_key: dict[tuple[str, str], dict] = {}
        self.last_rpc_params: dict | None = None

    def table(self, name: str):
        return _FakeTableQuery(self, name)

    def rpc(self, fn_name: str, params: dict):
        return _FakeRpcCall(self, fn_name, params)


@pytest.fixture
def fake_supabase(monkeypatch):
    client = _FakeSupabaseClient()
    monkeypatch.setattr(config, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(config, "SUPABASE_SERVICE_KEY", "service-role-test-key")
    monkeypatch.setattr(config, "TEST_USER_ID", "00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(vector_store, "_get_supabase_client", lambda: client)
    monkeypatch.setattr(vector_store, "_get_embeddings", lambda: _FakeEmbedder768())
    return client


def test_reuploading_same_pdf_per_user_creates_no_duplicates(fake_supabase):
    chunks = [
        {"id": "hash1_1_0", "file": "dbms.pdf", "page": 1, "text": "SQL basics."},
        {
            "id": "hash1_12_0",
            "file": "dbms.pdf",
            "page": 12,
            "text": "Normalization and 2NF remove partial dependencies.",
        },
    ]

    assert vector_store.add_chunks(chunks) == 2
    assert vector_store.add_chunks(chunks) == 2

    assert len(fake_supabase.documents_by_key) == 1
    assert len(fake_supabase.chunks_by_key) == 2
    assert vector_store.list_indexed_pdfs() == ["dbms.pdf"]


def test_same_pdf_for_different_users_stays_isolated(fake_supabase):
    chunks = [
        {"id": "hash1_12_0", "file": "dbms.pdf", "page": 12, "text": "2NF normalization."}
    ]
    user_a = "00000000-0000-0000-0000-000000000001"
    user_b = "00000000-0000-0000-0000-000000000002"

    vector_store.add_chunks(chunks, user_id=user_a)
    vector_store.add_chunks(chunks, user_id=user_b)

    assert len(fake_supabase.documents_by_key) == 2
    assert len(fake_supabase.chunks_by_key) == 2
    assert vector_store.search("2NF", "dbms.pdf", user_id=user_a)[0]["file"] == "dbms.pdf"
    assert vector_store.search("2NF", "other.pdf", user_id=user_a) == []


def test_search_keeps_return_format_and_calls_match_chunks(fake_supabase):
    vector_store.add_chunks(
        [
            {"id": "h1_1_0", "file": "dbms.pdf", "page": 1, "text": "SQL joins SQL."},
            {
                "id": "h1_12_0",
                "file": "dbms.pdf",
                "page": 12,
                "text": "Normalization normalization 2NF removes partial dependencies.",
            },
        ]
    )

    results = vector_store.search("normalization", "dbms.pdf", k=2)

    assert len(results) == 2
    assert all(set(r.keys()) == {"text", "page", "file", "distance"} for r in results)
    assert results[0]["file"] == "dbms.pdf"
    assert results[0]["page"] == 12
    assert isinstance(results[0]["distance"], float)
    assert fake_supabase.last_rpc_params["p_user_id"] == config.TEST_USER_ID
    assert fake_supabase.last_rpc_params["match_count"] == 2
    assert fake_supabase.last_rpc_params["p_document_id"] is not None


def test_persists_across_client_recreation(monkeypatch):
    """Simulate app restart using the same backing store tables."""
    shared = _FakeSupabaseClient()
    monkeypatch.setattr(config, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(config, "SUPABASE_SERVICE_KEY", "service-role-test-key")
    monkeypatch.setattr(vector_store, "_get_embeddings", lambda: _FakeEmbedder768())
    monkeypatch.setattr(vector_store, "_get_supabase_client", lambda: shared)

    vector_store.add_chunks(
        [{"id": "h1_12_0", "file": "dbms.pdf", "page": 12, "text": "2NF normalization."}]
    )

    # Simulate a fresh client after restart reading from the same Supabase backend.
    monkeypatch.setattr(vector_store, "_get_supabase_client", lambda: shared)
    results = vector_store.search("normalization", "dbms.pdf", k=1)
    assert len(results) == 1
    assert results[0]["file"] == "dbms.pdf"


def test_gemini_embedding_2_uses_official_format_and_768_dims(monkeypatch):
    calls = []

    class _FakeModels:
        def embed_content(self, *, model, contents, config):
            calls.append((model, contents, config.output_dimensionality))
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * 768)])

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


def test_missing_supabase_credentials_raises_clear_error(monkeypatch):
    monkeypatch.setattr(config, "SUPABASE_URL", "")
    monkeypatch.setattr(config, "SUPABASE_SERVICE_KEY", "")

    assert vector_store.list_indexed_pdfs() == []
    with pytest.raises(RuntimeError, match="SUPABASE_URL and SUPABASE_SERVICE_KEY"):
        vector_store.add_chunks(
            [{"id": "x_1_0", "file": "a.pdf", "page": 1, "text": "hello"}]
        )


def test_dimension_mismatch_raises_clear_error(fake_supabase, monkeypatch):
    class _WrongDimEmbedder(Embeddings):
        def embed_documents(self, texts):
            return [[0.1] * 1024 for _ in texts]

        def embed_query(self, text):
            return [0.1] * 1024

    monkeypatch.setattr(vector_store, "_get_embeddings", lambda: _WrongDimEmbedder())

    with pytest.raises(RuntimeError, match="Expected 768-dimensional embeddings"):
        vector_store.add_chunks(
            [{"id": "x_1_0", "file": "a.pdf", "page": 1, "text": "hello"}]
        )


def test_rate_limit_error_gives_clear_message(fake_supabase, monkeypatch):
    class _LimitedEmbedder(Embeddings):
        def embed_documents(self, texts):
            raise Exception("429 RESOURCE_EXHAUSTED: quota exceeded")

        def embed_query(self, text):
            raise Exception("429 RESOURCE_EXHAUSTED: quota exceeded")

    monkeypatch.setattr(vector_store, "_get_embeddings", lambda: _LimitedEmbedder())

    with pytest.raises(RuntimeError, match="(?i)rate limit"):
        vector_store.add_chunks(
            [{"id": "x_1_0", "file": "a.pdf", "page": 1, "text": "hello"}]
        )


def test_schema_sql_contains_required_definitions():
    sql = (Path(__file__).resolve().parent.parent / "supabase" / "schema.sql").read_text(
        encoding="utf-8"
    )
    lower = sql.lower()
    assert "create extension if not exists vector" in lower
    assert "vector(768)" in lower
    assert "user_id uuid not null" in lower
    assert "unique (user_id, content_hash)" in lower
    assert "enable row level security" in lower
    assert "create or replace function match_chunks" in lower
    assert "<=>" in lower
    assert "create table if not exists attempts" in lower
    assert "alter table attempts enable row level security" in lower
