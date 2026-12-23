"""Tests for core.rag."""

from types import SimpleNamespace

import pytest

import config
from core import rag


def test_answer_uses_context_only_and_builds_citations_from_metadata(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    captured = {}

    def _fake_search(question, filename):
        captured["search_args"] = (question, filename)
        return [
            {
                "file": "dbms.pdf",
                "page": 12,
                "text": "Second Normal Form (2NF) removes partial dependencies.",
                "distance": 0.12,
            }
        ]

    class _FakeLLM:
        def __init__(self, **kwargs):
            captured["llm_kwargs"] = kwargs

        def invoke(self, prompt):
            captured["prompt"] = prompt
            # Model tries to spoof a citation; rag.answer must ignore it for sources.
            return SimpleNamespace(
                content="2NF removes partial dependencies. (Source: fake.pdf, page 99)"
            )

    monkeypatch.setattr(rag, "search", _fake_search)
    monkeypatch.setattr(rag, "ChatOllama", _FakeLLM)

    result = rag.answer("What is 2NF?", "dbms.pdf")

    assert captured["search_args"] == ("What is 2NF?", "dbms.pdf")
    assert captured["llm_kwargs"] == {
        "model": config.LLM_MODEL,
        "temperature": 0,
        "reasoning": False,
        "num_ctx": 8192,
    }
    assert "ONLY the context" in captured["prompt"]
    assert "NOT_FOUND" in captured["prompt"]
    assert "Second Normal Form (2NF)" in captured["prompt"]
    assert "2NF removes partial dependencies." in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["file"] == "dbms.pdf"
    assert result["sources"][0]["page"] == 12
    assert "partial dependencies" in result["sources"][0]["snippet"]
    assert result["retrieved"] == [
        {
            "file": "dbms.pdf",
            "page": 12,
            "distance": 0.12,
            "within_threshold": True,
        }
    ]


def test_answer_without_matching_chunks_skips_llm(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, f: [])

    def _should_not_be_called(**kwargs):
        raise AssertionError("ChatOllama should not be called when no chunks match")

    monkeypatch.setattr(rag, "ChatOllama", _should_not_be_called)

    result = rag.answer("Anything?", "dbms.pdf")
    assert result["answer"] == "Information not found"
    assert result["sources"] == []
    assert result["retrieved"] == []


def test_answer_skips_llm_when_all_chunks_exceed_max_distance(monkeypatch):
    monkeypatch.setattr(
        rag,
        "search",
        lambda q, f: [
            {
                "file": "dbms.pdf",
                "page": 3,
                "text": "Database schema concepts.",
                "distance": 0.85,
            }
        ],
    )

    def _should_not_be_called(**kwargs):
        raise AssertionError("ChatOllama should not be called when distance > MAX_DISTANCE")

    monkeypatch.setattr(rag, "ChatOllama", _should_not_be_called)

    result = rag.answer("Who won the 2011 cricket World Cup?", "dbms.pdf")
    assert result["answer"] == "Information not found"
    assert result["sources"] == []
    assert result["retrieved"] == [
        {
            "file": "dbms.pdf",
            "page": 3,
            "distance": 0.85,
            "within_threshold": False,
        }
    ]


def test_model_not_found_token_maps_to_message_with_no_sources(monkeypatch):
    monkeypatch.setattr(
        rag,
        "search",
        lambda q, f: [
            {"file": "dbms.pdf", "page": 4, "text": "Unrelated DBMS text.", "distance": 0.4}
        ],
    )

    class _NotFoundLLM:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt):
            return SimpleNamespace(content="NOT_FOUND")

    monkeypatch.setattr(rag, "ChatOllama", _NotFoundLLM)

    result = rag.answer("Who won the 2011 cricket World Cup?", "dbms.pdf")
    assert result["answer"] == "Information not found"
    assert result["sources"] == []
    assert len(result["retrieved"]) == 1


def test_only_chunks_within_max_distance_enter_context_and_sources(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        rag,
        "search",
        lambda q, f: [
            {"file": "dbms.pdf", "page": 12, "text": "NEAR_CHUNK", "distance": 0.3},
            {"file": "dbms.pdf", "page": 20, "text": "FAR_CHUNK", "distance": 0.9},
        ],
    )

    class _FakeLLM:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt):
            captured["prompt"] = prompt
            return SimpleNamespace(content="Grounded answer.")

    monkeypatch.setattr(rag, "ChatOllama", _FakeLLM)

    result = rag.answer("Question?", "dbms.pdf")
    assert "NEAR_CHUNK" in captured["prompt"]
    assert "FAR_CHUNK" not in captured["prompt"]
    assert [s["page"] for s in result["sources"]] == [12]
    assert [r["within_threshold"] for r in result["retrieved"]] == [True, False]


def test_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="enter a question"):
        rag.answer("   ", "dbms.pdf")


def test_answer_translates_ollama_connection_error(monkeypatch):
    monkeypatch.setattr(
        rag,
        "search",
        lambda q, f: [{"file": "dbms.pdf", "page": 1, "text": "ctx", "distance": 0.1}],
    )

    class _DownLLM:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt):
            raise ConnectionError("Connection refused: localhost:11434")

    monkeypatch.setattr(rag, "ChatOllama", _DownLLM)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")

    with pytest.raises(RuntimeError, match="(?i)ollama is not running"):
        rag.answer("What is DBMS?", "dbms.pdf")


def test_answer_with_gemini_provider_and_citations(monkeypatch):
    captured = {}
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(
        rag,
        "search",
        lambda q, f: [
            {
                "file": "dbms.pdf",
                "page": 12,
                "text": "Second Normal Form (2NF) removes partial dependencies.",
                "distance": 0.18,
            }
        ],
    )

    class _FakeGemini:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def invoke(self, prompt):
            return SimpleNamespace(content="2NF removes partial dependencies.")

    monkeypatch.setattr(rag, "ChatGoogleGenerativeAI", _FakeGemini)

    result = rag.answer("What is 2NF?", "dbms.pdf")

    assert captured["kwargs"] == {
        "model": "gemini-3.5-flash-lite",
        "google_api_key": "test-key",
        "temperature": 0,
    }
    assert result["answer"] == "2NF removes partial dependencies."
    assert result["sources"][0]["file"] == "dbms.pdf"
    assert result["sources"][0]["page"] == 12


def test_answer_gemini_rate_limit_gives_clear_message(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        rag,
        "search",
        lambda q, f: [{"file": "dbms.pdf", "page": 1, "text": "ctx", "distance": 0.1}],
    )

    class _LimitedGemini:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt):
            raise Exception("429 RESOURCE_EXHAUSTED: rate limit exceeded")

    monkeypatch.setattr(rag, "ChatGoogleGenerativeAI", _LimitedGemini)

    with pytest.raises(RuntimeError, match="(?i)rate limit"):
        rag.answer("What is 2NF?", "dbms.pdf")


def test_answer_gemini_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(
        rag,
        "search",
        lambda q, f: [{"file": "dbms.pdf", "page": 1, "text": "ctx", "distance": 0.1}],
    )

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        rag.answer("What is 2NF?", "dbms.pdf")
