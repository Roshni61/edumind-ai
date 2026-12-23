"""Tests for core.pdf_reader."""

from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from core.pdf_reader import extract_pages


def _make_pdf(page_texts: list[str | None], password: str | None = None) -> bytes:
    """Build a minimal valid PDF in memory with optional text per page."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        if text is not None:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            stream = DecodedStreamObject()
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
            page[NameObject("/MediaBox")] = page.mediabox
    if password is not None:
        writer.encrypt(password)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_extract_three_page_pdf():
    pdf_bytes = _make_pdf(["Intro to DBMS", "Relational Algebra", "SQL Joins"])
    pages = extract_pages(pdf_bytes, "dbms.pdf")
    assert len(pages) == 3
    assert [p["page"] for p in pages] == [1, 2, 3]
    assert all(p["file"] == "dbms.pdf" for p in pages)
    assert "Relational Algebra" in pages[1]["text"]


def test_skips_empty_pages_and_preserves_page_numbers():
    pdf_bytes = _make_pdf(["Page one", None, "   ", "Page four"])
    pages = extract_pages(pdf_bytes, "notes.pdf")
    assert [(p["page"], p["text"]) for p in pages] == [
        (1, "Page one"),
        (4, "Page four"),
    ]


def test_scanned_pdf_raises_expected_message():
    pdf_bytes = _make_pdf([None, "   "])
    with pytest.raises(ValueError, match="^Scanned PDF not supported yet$"):
        extract_pages(pdf_bytes, "scan.pdf")


def test_corrupt_and_empty_pdf_raise_clear_error():
    with pytest.raises(ValueError, match="(?i)corrupt|empty"):
        extract_pages(b"", "empty.pdf")
    with pytest.raises(ValueError, match="(?i)corrupt|invalid"):
        extract_pages(b"not a pdf at all", "broken.pdf")


def test_encrypted_pdf_raises_clear_error():
    pdf_bytes = _make_pdf(["Secret content"], password="secret")
    with pytest.raises(ValueError, match="(?i)encrypted|password"):
        extract_pages(pdf_bytes, "locked.pdf")
