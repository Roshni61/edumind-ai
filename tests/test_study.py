"""Tests for core.study topic extraction and caching."""

import json
from types import SimpleNamespace

import pytest

from core import study


def test_extract_topics_batches_merges_caps_at_ten_and_caches(monkeypatch):
    prompts = []
    saved = {}

    chunks = [
        {"page": i, "text": f"Topic content on page {i}. " * 30}
        for i in range(1, 20)
    ]

    monkeypatch.setattr(study, "BATCH_CHAR_LIMIT", 1500)
    monkeypatch.setattr(
        study,
        "get_document_id_and_chunks",
        lambda filename, user_id=None: ("doc-1", chunks),
    )
    monkeypatch.setattr(study, "get_cached_topics", lambda doc_id: None)
    monkeypatch.setattr(
        study,
        "save_cached_topics",
        lambda doc_id, topics: saved.update({"doc_id": doc_id, "topics": topics}),
    )

    class _FakeLLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            if "Merge and deduplicate" in prompt:
                merged = [
                    {
                        "title": "Normalization",
                        "summary": "reduces redundancy",
                        "pages": [11, 12, 13, 14],
                    }
                ] + [
                    {"title": f"Topic {i}", "summary": "key idea", "pages": str(i)}
                    for i in range(2, 13)
                ]
                return SimpleNamespace(content=json.dumps(merged))
            return SimpleNamespace(
                content=json.dumps(
                    [
                        {
                            "title": "Normalization",
                            "summary": "reduces redundancy",
                            "pages": "11-14",
                        }
                    ]
                )
            )

    monkeypatch.setattr(study, "_get_llm", lambda: _FakeLLM())

    result = study.extract_important_topics("dbms.pdf", user_id="u1")

    assert result["cached"] is False
    assert result["filename"] == "dbms.pdf"
    assert len(result["topics"]) == 10
    assert result["topics"][0] == {
        "title": "Normalization",
        "summary": "reduces redundancy",
        "pages": "11-14",
    }
    assert len(prompts) >= 3  # multiple batches + merge pass
    assert saved["doc_id"] == "doc-1"
    assert len(saved["topics"]) == 10


def test_extract_topics_returns_cached_without_calling_llm(monkeypatch):
    cached = [
        {"title": "Normalization", "summary": "reduces redundancy", "pages": "11-14"}
    ]
    monkeypatch.setattr(
        study,
        "get_document_id_and_chunks",
        lambda filename, user_id=None: ("doc-1", [{"page": 11, "text": "x"}]),
    )
    monkeypatch.setattr(study, "get_cached_topics", lambda doc_id: cached)

    def _should_not_run():
        raise AssertionError("LLM should not be called when topics are cached")

    monkeypatch.setattr(study, "_get_llm", _should_not_run)

    result = study.extract_important_topics("dbms.pdf", user_id="u1")
    assert result == {"filename": "dbms.pdf", "topics": cached, "cached": True}


def test_extract_topics_missing_document_raises_value_error(monkeypatch):
    monkeypatch.setattr(
        study, "get_document_id_and_chunks", lambda filename, user_id=None: (None, [])
    )
    with pytest.raises(ValueError, match="not found"):
        study.extract_important_topics("missing.pdf", user_id="u1")


def test_parse_topics_handles_code_fences_and_page_prefix():
    raw = """```json
    [{"title": "SQL Joins", "summary": "combines rows", "pages": "pages 5-7"}]
    ```"""
    assert study._parse_topics_json(raw) == [
        {"title": "SQL Joins", "summary": "combines rows", "pages": "5-7"}
    ]
