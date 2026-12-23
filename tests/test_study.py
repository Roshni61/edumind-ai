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


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not json",
        json.dumps([{"question": "Q?", "options": ["A", "B", "C"], "correct_index": 0}]),
        json.dumps(
            [
                {
                    "question": "Q?",
                    "options": ["A", "B", "C", "D"],
                    "correct_index": True,
                }
            ]
        ),
        json.dumps(
            [
                {
                    "question": "Q?",
                    "options": ["A", "B", "C", "D"],
                    "correct_index": 4,
                }
            ]
        ),
        json.dumps(
            [
                {
                    "question": "",
                    "options": ["A", "B", "C", "D"],
                    "correct_index": 0,
                }
            ]
        ),
    ],
)
def test_validate_quiz_json_rejects_malformed_mcqs(bad_payload):
    with pytest.raises(ValueError):
        study._validate_quiz_json(bad_payload, expected_count=1)


def test_submit_quiz_grades_three_of_five_as_60_percent_and_blocks_resubmit(monkeypatch):
    questions = [
        {
            "id": f"q{i}",
            "question": f"Q{i}?",
            "options": ["A", "B", "C", "D"],
            "correct_index": 0,
            "explanation": "A is right",
        }
        for i in range(1, 6)
    ]
    attempts = {}

    monkeypatch.setattr(
        study,
        "get_quiz_for_user",
        lambda qid, user_id=None: {
            "id": qid,
            "topic": "Normalization",
            "questions": questions,
        }
        if qid == "quiz-1"
        else None,
    )
    monkeypatch.setattr(
        study, "get_attempt_for_quiz", lambda qid: attempts.get(qid)
    )

    def _fake_save(quiz_id, user_id, topic, score, total, percentage, answers):
        row = {
            "id": "attempt-1",
            "quiz_id": quiz_id,
            "topic": topic,
            "score": score,
            "total": total,
            "percentage": percentage,
        }
        attempts[quiz_id] = row
        return row

    monkeypatch.setattr(study, "save_attempt", _fake_save)

    result = study.submit_quiz(
        "quiz-1",
        {"q1": 0, "q2": 0, "q3": 0, "q4": 1, "q5": 2},
        user_id="u1",
    )

    assert result["score"] == 3
    assert result["total"] == 5
    assert result["percentage"] == 60.0
    assert sum(1 for r in result["results"] if r["is_correct"]) == 3

    with pytest.raises(ValueError, match="already been submitted"):
        study.submit_quiz("quiz-1", {"q1": 0}, user_id="u1")


def test_get_progress_computes_topic_averages_and_weak_topics(monkeypatch):
    monkeypatch.setattr(
        study,
        "list_attempts",
        lambda user_id=None: [
            {
                "id": "a1",
                "quiz_id": "q1",
                "topic": "Normalization",
                "score": 3,
                "total": 5,
                "percentage": 60.0,
                "created_at": "2026-12-23T10:00:00Z",
            },
            {
                "id": "a2",
                "quiz_id": "q2",
                "topic": "Indexing",
                "score": 2,
                "total": 5,
                "percentage": 40.0,
                "created_at": "2026-12-23T09:00:00Z",
            },
            {
                "id": "a3",
                "quiz_id": "q3",
                "topic": "Indexing",
                "score": 3,
                "total": 5,
                "percentage": 60.0,
                "created_at": "2026-12-23T08:00:00Z",
            },
        ],
    )

    progress = study.get_progress(user_id="u1")

    assert len(progress["history"]) == 3
    assert progress["topic_averages"][0] == {
        "topic": "Indexing",
        "average": 50.0,
        "attempts": 2,
        "score": 5,
        "total": 10,
    }
    assert progress["topic_averages"][1]["topic"] == "Normalization"
    assert progress["topic_averages"][1]["average"] == 60.0
    # Strictly below 60%: Indexing (50%) is weak, Normalization (60%) is not.
    assert [w["topic"] for w in progress["weak_topics"]] == ["Indexing"]
