"""Tests for core.chunker."""

from core.chunker import chunk_pages


def test_long_page_splits_into_expected_chunks():
    text = ("DBMS normalization reduces redundancy. " * 65)[:2500]
    pages = [{"file": "dbms.pdf", "page": 4, "text": text}]

    chunks = chunk_pages(pages)

    assert len(chunks) == 3
    assert all(c["file"] == "dbms.pdf" for c in chunks)
    assert all(c["page"] == 4 for c in chunks)
    assert all(set(c.keys()) == {"id", "file", "page", "text"} for c in chunks)
    assert len({c["id"] for c in chunks}) == 3


def test_chunks_never_cross_pages():
    pages = [
        {"file": "notes.pdf", "page": 1, "text": "ALPHA_MARKER " * 10},
        {"file": "notes.pdf", "page": 2, "text": "BETA_MARKER " * 10},
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 2
    assert chunks[0]["page"] == 1
    assert "BETA_MARKER" not in chunks[0]["text"]
    assert chunks[1]["page"] == 2
    assert "ALPHA_MARKER" not in chunks[1]["text"]


def test_ids_depend_on_file_content_hash_page_and_index():
    pages_a = [{"file": "doc.pdf", "page": 2, "text": "A" * 1500}]
    pages_a_repeat = [{"file": "doc.pdf", "page": 2, "text": "A" * 1500}]
    pages_b = [{"file": "doc.pdf", "page": 2, "text": "B" * 1500}]

    chunks_a = chunk_pages(pages_a)
    chunks_a_repeat = chunk_pages(pages_a_repeat)
    chunks_b = chunk_pages(pages_b)

    assert [c["id"] for c in chunks_a] == [c["id"] for c in chunks_a_repeat]
    assert chunks_a[0]["id"].endswith("_2_0")
    assert chunks_a[1]["id"].endswith("_2_1")
    assert chunks_a[0]["id"] != chunks_b[0]["id"]


def test_empty_pages_returns_empty_list():
    assert chunk_pages([]) == []
