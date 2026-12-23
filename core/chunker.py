"""Text chunking utilities for splitting extracted document content."""

import hashlib
from collections import defaultdict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE


def _compute_file_hashes(pages: list[dict]) -> dict[str, str]:
    """Compute a deterministic content hash per file from its extracted pages."""
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for entry in pages:
        grouped[entry["file"]].append((entry["page"], entry["text"]))

    hashes: dict[str, str] = {}
    for filename, items in grouped.items():
        digest = hashlib.sha256()
        for page_num, text in sorted(items, key=lambda item: item[0]):
            digest.update(f"{page_num}\0{text}\n".encode("utf-8"))
        hashes[filename] = digest.hexdigest()[:16]
    return hashes


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split extracted pages into overlapping chunks without crossing page boundaries.

    Each returned chunk dict contains ``id``, ``file``, ``page``, and ``text``,
    where ``id`` combines the file content hash, page number, and chunk index.
    """
    if not pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    file_hashes = _compute_file_hashes(pages)

    chunks: list[dict] = []
    for entry in pages:
        filename = entry["file"]
        page_num = entry["page"]
        text = entry["text"]
        file_hash = file_hashes[filename]

        for idx, chunk_text in enumerate(splitter.split_text(text)):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue
            chunks.append(
                {
                    "id": f"{file_hash}_{page_num}_{idx}",
                    "file": filename,
                    "page": page_num,
                    "text": chunk_text,
                }
            )

    return chunks
