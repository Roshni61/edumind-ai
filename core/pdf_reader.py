"""PDF text extraction utilities for EduMind AI."""

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError


def extract_pages(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract non-empty text page by page from PDF bytes.

    Returns a list of dicts with keys ``file``, ``page`` (1-indexed), and ``text``.
    Raises ``ValueError`` with a user-friendly message for corrupt, encrypted,
    or scanned (no extractable text) PDFs.
    """
    if not file_bytes:
        raise ValueError(f"Could not read '{filename}': the PDF file is empty or corrupt.")

    try:
        reader = PdfReader(BytesIO(file_bytes))
    except PdfReadError as exc:
        raise ValueError(
            f"Could not read '{filename}': the PDF file is corrupt or invalid."
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Could not read '{filename}': failed to open PDF ({exc})."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise ValueError(
                f"Could not read '{filename}': the PDF is encrypted or password-protected."
            ) from exc
        if not decrypted:
            raise ValueError(
                f"Could not read '{filename}': the PDF is encrypted or password-protected."
            )

    pages: list[dict] = []
    try:
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"file": filename, "page": index, "text": text})
    except FileNotDecryptedError as exc:
        raise ValueError(
            f"Could not read '{filename}': the PDF is encrypted or password-protected."
        ) from exc
    except PdfReadError as exc:
        raise ValueError(
            f"Could not read '{filename}': the PDF file is corrupt or invalid."
        ) from exc

    if not pages:
        raise ValueError("Scanned PDF not supported yet")

    return pages
