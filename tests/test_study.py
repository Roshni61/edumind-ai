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


def _sample_mcqs(count: int) -> list[dict]:
    return [
        {
            "question": f"MCQ {i}?",
            "options": [f"A{i}", f"B{i}", f"C{i}", f"D{i}"],
            "correct_index": i % 4,
            "explanation": f"Because option {i % 4} is right.",
        }
        for i in range(1, count + 1)
    ]


def test_generate_quiz_retries_once_stores_answers_and_hides_them(monkeypatch):
    stored = {}
    calls = []

    monkeypatch.setattr(
        study,
        "search",
        lambda topic, filename, k=None, user_id=None: [
            {"file": "dbms.pdf", "page": 12, "text": "2NF info", "distance": 0.1}
        ],
    )
    monkeypatch.setattr(
        study,
        "get_document_id_and_chunks",
        lambda filename, user_id=None: ("doc-12", []),
    )

    def _fake_save(user_id, document_id, topic, questions):
        stored.update(
            {
                "user_id": user_id,
                "document_id": document_id,
                "topic": topic,
                "questions": questions,
            }
        )
        return "quiz-uuid-1"

    monkeypatch.setattr(study, "save_quiz", _fake_save)

    class _RetryingLLM:
        def invoke(self, prompt):
            calls.append(prompt)
            if len(calls) == 1:
                return SimpleNamespace(content="not valid json at all")
            return SimpleNamespace(content=json.dumps(_sample_mcqs(5)))

    monkeypatch.setattr(study, "_get_llm", lambda: _RetryingLLM())

    result = study.generate_quiz("Normalization", 5, "dbms.pdf", user_id="u1")

    assert len(calls) == 2
    assert "failed validation" in calls[1].lower()
    assert result["quiz_id"] == "quiz-uuid-1"
    assert result["count"] == 5
    assert len(result["questions"]) == 5
    for q in result["questions"]:
        assert set(q.keys()) == {"id", "question", "options"}
        assert len(q["options"]) == 4
        assert "correct_index" not in q
        assert "explanation" not in q

    # Stored server-side WITH correct_index and explanation.
    assert len(stored["questions"]) == 5
    assert "correct_index" in stored["questions"][0]
    assert "explanation" in stored["questions"][0]


def test_generate_quiz_rejects_invalid_count():
    with pytest.raises(ValueError, match="5 or 10"):
        study.generate_quiz("Normalization", 7, "dbms.pdf", user_id="u1")


def test_generate_quiz_fails_after_second_invalid_attempt(monkeypatch):
    monkeypatch.setattr(
        study,
        "search",
        lambda topic, filename, k=None, user_id=None: [
            {"file": "dbms.pdf", "page": 1, "text": "ctx", "distance": 0.1}
        ],
    )
    calls = 0

    class _BadLLM:
        def invoke(self, prompt):
            nonlocal calls
            calls += 1
            return SimpleNamespace(content='[{"question": "bad", "options": ["only one"]}]')

    monkeypatch.setattr(study, "_get_llm", lambda: _BadLLM())

    with pytest.raises(ValueError, match="after retry"):
        study.generate_quiz("Normalization", 5, "dbms.pdf", user_id="u1")
    assert calls == 2
