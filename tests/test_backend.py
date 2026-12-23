"""Tests for backend.main FastAPI endpoints and Supabase Auth verification."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import config
from backend import main


class _FakeAuth:
    def __init__(self, valid_tokens: dict[str, str]):
        self._valid_tokens = valid_tokens

    def get_user(self, token: str):
        if token not in self._valid_tokens:
            raise ValueError("Invalid token")
        return SimpleNamespace(user=SimpleNamespace(id=self._valid_tokens[token]))


class _FakeSupabaseClient:
    def __init__(self, valid_tokens: dict[str, str]):
        self.auth = _FakeAuth(valid_tokens)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(config, "SUPABASE_SERVICE_KEY", "service-role-test-key")
    fake = _FakeSupabaseClient({"good-token": "user-uuid-123"})
    monkeypatch.setattr(main, "_get_supabase_client", lambda: fake)
    return TestClient(main.app)


def test_health_is_public(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_protected_endpoints_require_token(client):
    assert client.get("/documents").status_code == 401
    assert client.post("/ask", json={"question": "What is 2NF?"}).status_code == 401
    assert (
        client.post(
            "/documents",
            files={"file": ("dbms.pdf", b"%PDF-1.4", "application/pdf")},
        ).status_code
        == 401
    )


def test_invalid_token_returns_401(client):
    resp = client.post(
        "/ask",
        headers={"Authorization": "Bearer bad-token"},
        json={"question": "What is 2NF?"},
    )
    assert resp.status_code == 401

    malformed = client.post(
        "/ask",
        headers={"Authorization": "Basic abc123"},
        json={"question": "What is 2NF?"},
    )
    assert malformed.status_code == 401

    empty_bearer = client.post(
        "/ask",
        headers={"Authorization": "Bearer "},
        json={"question": "What is 2NF?"},
    )
    assert empty_bearer.status_code == 401


def test_ask_uses_user_id_from_token_never_from_request(client, monkeypatch):
    captured = {}

    def _fake_answer(question, filename=None, user_id=None):
        captured["args"] = (question, filename, user_id)
        return {
            "answer": "2NF removes partial dependencies.",
            "sources": [{"file": "dbms.pdf", "page": 12, "snippet": "2NF..."}],
            "retrieved": [],
        }

    monkeypatch.setattr(main, "answer", _fake_answer)

    resp = client.post(
        "/ask",
        headers={"Authorization": "Bearer good-token"},
        json={
            "question": "What is 2NF?",
            "filename": "dbms.pdf",
            "user_id": "spoofed-user-id",
        },
    )

    assert resp.status_code == 200
    assert captured["args"] == ("What is 2NF?", "dbms.pdf", "user-uuid-123")
    assert resp.json() == {
        "answer": "2NF removes partial dependencies.",
        "sources": [{"file": "dbms.pdf", "page": 12, "snippet": "2NF..."}],
    }


def test_get_documents_scoped_to_authenticated_user(client, monkeypatch):
    captured = {}

    def _fake_list(user_id=None):
        captured["user_id"] = user_id
        return ["dbms.pdf"]

    monkeypatch.setattr(main, "list_indexed_pdfs", _fake_list)

    resp = client.get(
        "/documents", headers={"Authorization": "Bearer good-token"}
    )
    assert resp.status_code == 200
    assert captured["user_id"] == "user-uuid-123"
    assert resp.json() == {"documents": ["dbms.pdf"]}


def test_upload_document_rejects_non_pdf_and_oversized_files(client):
    headers = {"Authorization": "Bearer good-token"}

    non_pdf = client.post(
        "/documents",
        headers=headers,
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert non_pdf.status_code == 400

    wrong_mime = client.post(
        "/documents",
        headers=headers,
        files={"file": ("notes.pdf", b"not pdf", "text/plain")},
    )
    assert wrong_mime.status_code == 400

    too_big = client.post(
        "/documents",
        headers=headers,
        files={
            "file": (
                "big.pdf",
                b"0" * (main.MAX_UPLOAD_BYTES + 1),
                "application/pdf",
            )
        },
    )
    assert too_big.status_code == 413


def test_upload_document_reuses_core_pipeline(client, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        main,
        "extract_pages",
        lambda b, name: [{"file": name, "page": 1, "text": "DBMS intro"}],
    )
    monkeypatch.setattr(
        main,
        "chunk_pages",
        lambda pages: [{"id": "h_1_0", "file": "dbms.pdf", "page": 1, "text": "DBMS intro"}],
    )

    def _fake_add(chunks, user_id=None):
        captured["user_id"] = user_id
        captured["count"] = len(chunks)
        return len(chunks)

    monkeypatch.setattr(main, "add_chunks", _fake_add)

    resp = client.post(
        "/documents",
        headers={"Authorization": "Bearer good-token"},
        files={"file": ("dbms.pdf", b"%PDF-1.4 content", "application/pdf")},
    )

    assert resp.status_code == 200
    assert captured == {"user_id": "user-uuid-123", "count": 1}
    assert resp.json() == {"filename": "dbms.pdf", "pages": 1, "chunks": 1}


def test_topics_requires_auth_and_uses_token_user_id(client, monkeypatch):
    assert client.post("/topics", json={"filename": "dbms.pdf"}).status_code == 401

    captured = {}

    def _fake_topics(filename, user_id=None, refresh=False):
        captured["args"] = (filename, user_id, refresh)
        return {
            "filename": filename,
            "topics": [
                {
                    "title": "Normalization",
                    "summary": "reduces redundancy",
                    "pages": "11-14",
                }
            ],
            "cached": True,
        }

    monkeypatch.setattr(main, "extract_important_topics", _fake_topics)

    resp = client.post(
        "/topics",
        headers={"Authorization": "Bearer good-token"},
        json={"filename": "dbms.pdf", "user_id": "spoofed"},
    )
    assert resp.status_code == 200
    assert captured["args"] == ("dbms.pdf", "user-uuid-123", False)
    assert resp.json()["cached"] is True
    assert resp.json()["topics"][0]["title"] == "Normalization"


def test_quiz_requires_auth_validates_count_and_hides_answers(client, monkeypatch):
    assert (
        client.post("/quiz", json={"topic": "Normalization", "count": 5}).status_code
        == 401
    )

    bad_count = client.post(
        "/quiz",
        headers={"Authorization": "Bearer good-token"},
        json={"topic": "Normalization", "count": 7},
    )
    assert bad_count.status_code == 422

    captured = {}

    def _fake_quiz(topic, count, filename=None, user_id=None):
        captured["args"] = (topic, count, filename, user_id)
        return {
            "quiz_id": "quiz-1",
            "topic": topic,
            "count": count,
            "questions": [
                {
                    "id": f"q{i}",
                    "question": f"Q{i}?",
                    "options": ["A", "B", "C", "D"],
                }
                for i in range(1, count + 1)
            ],
        }

    monkeypatch.setattr(main, "generate_quiz", _fake_quiz)

    resp = client.post(
        "/quiz",
        headers={"Authorization": "Bearer good-token"},
        json={
            "topic": "Normalization",
            "count": 5,
            "filename": "dbms.pdf",
            "user_id": "spoofed",
        },
    )
    assert resp.status_code == 200
    assert captured["args"] == ("Normalization", 5, "dbms.pdf", "user-uuid-123")
    data = resp.json()
    assert len(data["questions"]) == 5
    assert all(len(q["options"]) == 4 for q in data["questions"])
    assert all("correct_index" not in q for q in data["questions"])


def test_submit_quiz_and_progress_endpoints(client, monkeypatch):
    assert (
        client.post("/quiz/quiz-1/submit", json={"answers": {"q1": 0}}).status_code
        == 401
    )
    assert client.get("/progress").status_code == 401

    def _fake_submit(quiz_id, answers, user_id=None):
        assert quiz_id == "quiz-1"
        assert user_id == "user-uuid-123"
        return {
            "attempt_id": "a1",
            "quiz_id": quiz_id,
            "topic": "Normalization",
            "score": 3,
            "total": 5,
            "percentage": 60.0,
            "results": [],
        }

    monkeypatch.setattr(main, "submit_quiz", _fake_submit)
    submit_resp = client.post(
        "/quiz/quiz-1/submit",
        headers={"Authorization": "Bearer good-token"},
        json={"answers": {"q1": 0, "q2": 0, "q3": 0, "q4": 1, "q5": 2}},
    )
    assert submit_resp.status_code == 200
    assert submit_resp.json()["percentage"] == 60.0

    # Duplicate submission returns 409 Conflict.
    def _already_submitted(quiz_id, answers, user_id=None):
        raise ValueError("This quiz has already been submitted.")

    monkeypatch.setattr(main, "submit_quiz", _already_submitted)
    dup_resp = client.post(
        "/quiz/quiz-1/submit",
        headers={"Authorization": "Bearer good-token"},
        json={"answers": {"q1": 0}},
    )
    assert dup_resp.status_code == 409

    monkeypatch.setattr(
        main,
        "get_progress",
        lambda user_id=None: {
            "history": [],
            "topic_averages": [],
            "weak_topics": [],
        },
    )
    prog_resp = client.get(
        "/progress", headers={"Authorization": "Bearer good-token"}
    )
    assert prog_resp.status_code == 200
    assert set(prog_resp.json().keys()) == {
        "history",
        "topic_averages",
        "weak_topics",
    }
