"""Study helpers for topic extraction and quiz generation."""

import json
import re

import config
from core.rag import _get_llm, _raise_llm_error
from core.vector_store import (
    get_attempt_for_quiz,
    get_cached_topics,
    get_document_id_and_chunks,
    get_quiz_for_user,
    list_attempts,
    save_attempt,
    save_cached_topics,
    save_quiz,
    search,
)

MAX_TOPICS = 10
BATCH_CHAR_LIMIT = 12000
ALLOWED_QUIZ_COUNTS = (5, 10)
WEAK_TOPIC_THRESHOLD = 60.0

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


_QUIZ_PROMPT = """Create exactly {count} multiple-choice questions on the topic "{topic}" using ONLY the context below.
Return ONLY a valid JSON array (no markdown commentary) of exactly {count} objects with keys:
- "question": clear question string
- "options": array of exactly 4 distinct answer strings
- "correct_index": integer 0, 1, 2, or 3 indicating the single correct option
- "explanation": concise one-sentence explanation grounded in the context

Context:
{context}

JSON:"""

_QUIZ_RETRY_PROMPT = """Your previous response failed validation: {error}
Try again and return ONLY a valid JSON array of EXACTLY {count} MCQ objects for topic "{topic}".
Each object MUST have: "question" (non-empty string), "options" (array of exactly 4 non-empty strings), "correct_index" (integer 0-3), and "explanation" (string).

Context:
{context}

JSON:"""


def _validate_quiz_json(raw: str, expected_count: int) -> list[dict]:
    """Parse and strictly validate generated MCQ JSON."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Quiz response did not contain a JSON array.")

    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Quiz response contained invalid JSON: {exc}") from exc

    if not isinstance(parsed, list):
        raise ValueError("Quiz response must be a JSON array.")
    if len(parsed) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} questions, got {len(parsed)}."
        )

    validated: list[dict] = []
    for idx, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Question {idx} must be a JSON object.")

        question = item.get("question")
        options = item.get("options")
        correct_index = item.get("correct_index")
        explanation = item.get("explanation", "")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question {idx} is missing question text.")
        if (
            not isinstance(options, list)
            or len(options) != 4
            or any(not isinstance(opt, str) or not opt.strip() for opt in options)
        ):
            raise ValueError(f"Question {idx} must have exactly 4 non-empty options.")
        if (
            isinstance(correct_index, bool)
            or not isinstance(correct_index, int)
            or correct_index not in (0, 1, 2, 3)
        ):
            raise ValueError(
                f"Question {idx} must have correct_index as an integer from 0 to 3."
            )

        validated.append(
            {
                "id": f"q{idx}",
                "question": question.strip(),
                "options": [opt.strip() for opt in options],
                "correct_index": correct_index,
                "explanation": str(explanation or "").strip(),
            }
        )

    return validated


def generate_quiz(
    topic: str,
    count: int,
    filename: str | None = None,
    user_id: str | None = None,
) -> dict:
    """Generate 5 or 10 MCQs (retrying once on invalid JSON) and store answers server-side.

    Returns questions WITHOUT ``correct_index`` or ``explanation`` so correct
    answers are never sent to the browser before submission.
    """
    topic = topic.strip()
    if not topic:
        raise ValueError("Please enter a topic.")
    if count not in ALLOWED_QUIZ_COUNTS:
        raise ValueError("Quiz count must be 5 or 10.")

    chunks = search(topic, filename, k=max(config.TOP_K, 6), user_id=user_id)
    if not chunks:
        raise ValueError("No matching content found for that topic.")

    context = "\n\n---\n\n".join(
        f"[Page {chunk['page']}]\n{chunk['text']}" for chunk in chunks
    )

    last_error: ValueError | None = None
    validated: list[dict] | None = None
    for attempt in range(2):
        if attempt == 0:
            prompt = _QUIZ_PROMPT.format(count=count, topic=topic, context=context)
        else:
            prompt = _QUIZ_RETRY_PROMPT.format(
                error=last_error, count=count, topic=topic, context=context
            )
        raw = _invoke_llm(prompt)
        try:
            validated = _validate_quiz_json(raw, count)
            break
        except ValueError as exc:
            last_error = exc

    if validated is None:
        raise ValueError(f"Failed to generate a valid quiz after retry: {last_error}")

    document_id = None
    if filename:
        document_id, _ = get_document_id_and_chunks(filename, user_id=user_id)

    quiz_id = save_quiz(
        user_id=user_id,
        document_id=document_id,
        topic=topic,
        questions=validated,
    )

    public_questions = [
        {
            "id": q["id"],
            "question": q["question"],
            "options": q["options"],
        }
        for q in validated
    ]
    return {
        "quiz_id": quiz_id,
        "topic": topic,
        "count": count,
        "questions": public_questions,
    }


def submit_quiz(
    quiz_id: str,
    answers: dict[str, int],
    user_id: str | None = None,
) -> dict:
    """Grade a quiz attempt server-side (allowed once per quiz) and save it."""
    quiz_id = quiz_id.strip()
    if not quiz_id:
        raise ValueError("Quiz ID is required.")

    quiz = get_quiz_for_user(quiz_id, user_id=user_id)
    if not quiz:
        raise ValueError("Quiz not found.")

    if get_attempt_for_quiz(quiz_id) is not None:
        raise ValueError("This quiz has already been submitted.")

    questions = quiz.get("questions") or []
    total = len(questions)
    if total == 0:
        raise ValueError("Quiz has no questions to grade.")

    score = 0
    results: list[dict] = []
    sanitized_answers: dict[str, int] = {}

    for q in questions:
        q_id = str(q["id"])
        correct_index = int(q["correct_index"])
        selected = answers.get(q_id)
        if (
            isinstance(selected, bool)
            or not isinstance(selected, int)
            or selected not in (0, 1, 2, 3)
        ):
            selected_index = None
            is_correct = False
        else:
            selected_index = selected
            sanitized_answers[q_id] = selected
            is_correct = selected == correct_index

        if is_correct:
            score += 1

        results.append(
            {
                "id": q_id,
                "question": q["question"],
                "selected_index": selected_index,
                "correct_index": correct_index,
                "is_correct": is_correct,
                "explanation": q.get("explanation", ""),
            }
        )

    percentage = round((score / total) * 100, 1)
    attempt = save_attempt(
        quiz_id=quiz_id,
        user_id=user_id,
        topic=quiz["topic"],
        score=score,
        total=total,
        percentage=percentage,
        answers=sanitized_answers,
    )

    return {
        "attempt_id": str(attempt["id"]),
        "quiz_id": quiz_id,
        "topic": quiz["topic"],
        "score": score,
        "total": total,
        "percentage": percentage,
        "results": results,
    }


def get_progress(user_id: str | None = None) -> dict:
    """Summarize a user's quiz history, topic averages, and weak topics (< 60%)."""
    attempts = list_attempts(user_id=user_id)
    history = [
        {
            "attempt_id": str(row["id"]),
            "quiz_id": str(row["quiz_id"]),
            "topic": str(row["topic"]),
            "score": int(row["score"]),
            "total": int(row["total"]),
            "percentage": float(row["percentage"]),
            "created_at": str(row.get("created_at", "")),
        }
        for row in attempts
    ]

    grouped: dict[str, dict] = {}
    for item in history:
        key = item["topic"].strip().lower()
        if key not in grouped:
            grouped[key] = {
                "topic": item["topic"],
                "percentages": [],
                "attempts": 0,
                "score": 0,
                "total": 0,
            }
        bucket = grouped[key]
        bucket["percentages"].append(item["percentage"])
        bucket["attempts"] += 1
        bucket["score"] += item["score"]
        bucket["total"] += item["total"]

    topic_averages = [
        {
            "topic": bucket["topic"],
            "average": round(
                sum(bucket["percentages"]) / len(bucket["percentages"]), 1
            ),
            "attempts": bucket["attempts"],
            "score": bucket["score"],
            "total": bucket["total"],
        }
        for bucket in grouped.values()
    ]
    topic_averages.sort(key=lambda entry: (entry["average"], entry["topic"].lower()))

    weak_topics = [
        entry for entry in topic_averages if entry["average"] < WEAK_TOPIC_THRESHOLD
    ]

    return {
        "history": history,
        "topic_averages": topic_averages,
        "weak_topics": weak_topics,
    }
