"""Study helpers for topic extraction and quiz generation."""

import json
import re

from core.rag import _get_llm, _raise_llm_error
from core.vector_store import (
    get_cached_topics,
    get_document_id_and_chunks,
    save_cached_topics,
)

MAX_TOPICS = 10
BATCH_CHAR_LIMIT = 12000

_BATCH_PROMPT = """Extract the most important study topics from the document excerpt below.
Use ONLY the provided content and exact page numbers shown as [Page N].
Return ONLY a valid JSON array (no markdown commentary) of objects with keys:
- "title": short topic name (e.g. "Normalization")
- "summary": concise description (e.g. "reduces redundancy")
- "pages": page or range string (e.g. "11-14" or "3")

Return at most {limit} topics.

Excerpt:
{content}

JSON:"""

_MERGE_PROMPT = """Merge and deduplicate the candidate topics below into the {limit} most important study topics.
Preserve accurate page numbers and ranges.
Return ONLY a valid JSON array of objects with keys:
- "title": short topic name
- "summary": concise description
- "pages": page or range string (e.g. "11-14" or "3")

Candidates:
{candidates}

JSON:"""


def _format_pages(value: object) -> str:
    """Normalize a page field (string, int, or list of ints) into a compact label."""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        nums = sorted({int(v) for v in value if isinstance(v, (int, str)) and str(v).isdigit()})
        if not nums:
            return ""
        ranges: list[str] = []
        start = prev = nums[0]
        for num in nums[1:]:
            if num == prev + 1:
                prev = num
            else:
                ranges.append(f"{start}-{prev}" if start != prev else str(start))
                start = prev = num
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        return ", ".join(ranges)
    text = str(value or "").strip()
    return re.sub(r"(?i)^pages?\s*", "", text).strip()


def _parse_topics_json(raw: str) -> list[dict]:
    """Parse an LLM response containing a JSON array of topic dicts."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Model did not return a valid JSON list of topics.")

    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("Model returned malformed JSON for topics.") from exc

    if not isinstance(parsed, list):
        raise ValueError("Topics response must be a JSON array.")

    topics: list[dict] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        summary = str(item.get("summary", "")).strip()
        pages = _format_pages(item.get("pages", ""))
        if not title:
            continue
        topics.append({"title": title, "summary": summary, "pages": pages})
    return topics


def _build_batches(chunks: list[dict], max_chars: int = BATCH_CHAR_LIMIT) -> list[str]:
    """Group page-tagged chunks into batches bounded by ``max_chars``."""
    ordered = sorted(chunks, key=lambda c: c["page"])
    batches: list[str] = []
    current: list[str] = []
    current_len = 0

    for chunk in ordered:
        block = f"[Page {chunk['page']}]\n{chunk['text'].strip()}"
        block_len = len(block)
        if current and current_len + block_len + 2 > max_chars:
            batches.append("\n\n".join(current))
            current = [block]
            current_len = block_len
        else:
            current.append(block)
            current_len += block_len + (2 if len(current) > 1 else 0)

    if current:
        batches.append("\n\n".join(current))
    return batches


def _invoke_llm(prompt: str) -> str:
    try:
        llm = _get_llm()
        response = llm.invoke(prompt)
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise _raise_llm_error(exc) from exc
    return str(response.content).strip()


def extract_important_topics(
    filename: str,
    user_id: str | None = None,
    *,
    refresh: bool = False,
) -> dict:
    """Extract up to 10 important topics with page numbers, cached in Supabase.

    Returns ``{"filename": str, "topics": list[dict], "cached": bool}``.
    """
    filename = filename.strip()
    if not filename:
        raise ValueError("Please select a document.")

    document_id, chunks = get_document_id_and_chunks(filename, user_id=user_id)
    if not document_id:
        raise ValueError(f"Document '{filename}' was not found.")

    if not refresh:
        cached = get_cached_topics(document_id)
        if cached is not None:
            return {
                "filename": filename,
                "topics": cached[:MAX_TOPICS],
                "cached": True,
            }

    if not chunks:
        return {"filename": filename, "topics": [], "cached": False}

    batches = _build_batches(chunks)
    candidates: list[dict] = []
    for batch_text in batches:
        prompt = _BATCH_PROMPT.format(limit=MAX_TOPICS, content=batch_text)
        raw = _invoke_llm(prompt)
        candidates.extend(_parse_topics_json(raw))

    if len(batches) > 1 and candidates:
        merge_prompt = _MERGE_PROMPT.format(
            limit=MAX_TOPICS, candidates=json.dumps(candidates, ensure_ascii=False)
        )
        merged_raw = _invoke_llm(merge_prompt)
        topics = _parse_topics_json(merged_raw)[:MAX_TOPICS]
    else:
        topics = candidates[:MAX_TOPICS]

    save_cached_topics(document_id, topics)
    return {"filename": filename, "topics": topics, "cached": False}
