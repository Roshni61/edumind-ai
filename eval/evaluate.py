"""10-question RAG evaluation harness (7 answerable, 3 unanswerable).

Usage:
    python -m eval.evaluate              # Offline fixture evaluation + threshold sweep
    python -m eval.evaluate --live dbms.pdf  # Live evaluation against Supabase + LLM
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import config
from core import rag

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"

# Deterministic offline retrieval fixture reflecting calibrated cosine distances
# (typical relevant chunks: 0.20-0.52; off-topic chunks: 0.57-0.78).
_OFFLINE_FIXTURE: dict[str, list[dict]] = {
    "What is Second Normal Form (2NF)?": [
        {"file": "dbms.pdf", "page": 12, "text": "2NF removes partial dependencies on a composite key.", "distance": 0.22}
    ],
    "What problem does database normalization solve?": [
        {"file": "dbms.pdf", "page": 11, "text": "Normalization reduces redundancy and update anomalies.", "distance": 0.28}
    ],
    "When is a relation in Boyce-Codd Normal Form (BCNF)?": [
        {"file": "dbms.pdf", "page": 14, "text": "A relation is in BCNF when every determinant is a superkey.", "distance": 0.31}
    ],
    "What does the ACID acronym stand for in transactions?": [
        {"file": "dbms.pdf", "page": 18, "text": "ACID stands for Atomicity, Consistency, Isolation, Durability.", "distance": 0.25}
    ],
    "How does a B+ tree index speed up range queries?": [
        {"file": "dbms.pdf", "page": 22, "text": "B+ tree leaf nodes are linked for sequential range scans.", "distance": 0.36}
    ],
    "What is the difference between an INNER JOIN and a LEFT JOIN?": [
        {"file": "dbms.pdf", "page": 6, "text": "INNER JOIN keeps matched rows; LEFT JOIN keeps all left rows.", "distance": 0.29}
    ],
    "What is a foreign key constraint?": [
        {"file": "dbms.pdf", "page": 4, "text": "A foreign key enforces referential integrity across tables.", "distance": 0.33}
    ],
    "Who won the 2011 cricket World Cup?": [
        {"file": "dbms.pdf", "page": 1, "text": "Introduction to database management systems.", "distance": 0.74}
    ],
    "What is the capital city of Australia?": [
        {"file": "dbms.pdf", "page": 2, "text": "Relational data model overview.", "distance": 0.69}
    ],
    "How do you bake a chocolate sourdough loaf?": [
        {"file": "dbms.pdf", "page": 3, "text": "Entity-relationship diagrams and attributes.", "distance": 0.58}
    ],
}


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def evaluate_questions(
    questions: list[dict],
    filename: str | None = None,
    *,
    max_distance: float | None = None,
    offline: bool = True,
) -> dict:
    """Run the evaluation set and return page-match and rejection metrics."""
    threshold = config.MAX_DISTANCE if max_distance is None else max_distance
    answerable_total = sum(1 for q in questions if q["answerable"])
    unanswerable_total = sum(1 for q in questions if not q["answerable"])

    page_matches = 0
    rejections = 0
    details: list[dict] = []

    class _FixtureLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(content="Grounded answer from fixture context.")

    def _run_one(item: dict) -> dict:
        if offline:
            fixture_chunks = _OFFLINE_FIXTURE.get(item["question"], [])
            with (
                patch.object(config, "MAX_DISTANCE", threshold),
                patch.object(rag, "search", return_value=fixture_chunks),
                patch.object(rag, "_get_llm", return_value=_FixtureLLM()),
            ):
                return rag.answer(item["question"], filename)
        with patch.object(config, "MAX_DISTANCE", threshold):
            return rag.answer(item["question"], filename)

    for item in questions:
        result = _run_one(item)
        sources = result.get("sources") or []
        returned_pages = [s["page"] for s in sources]
        is_rejected = result["answer"] == rag.NOT_FOUND_MESSAGE and not sources

        if item["answerable"]:
            matched = item["expected_page"] in returned_pages
            if matched:
                page_matches += 1
            details.append(
                {
                    "question": item["question"],
                    "answerable": True,
                    "expected_page": item["expected_page"],
                    "returned_pages": returned_pages,
                    "ok": matched,
                }
            )
        else:
            if is_rejected:
                rejections += 1
            details.append(
                {
                    "question": item["question"],
                    "answerable": False,
                    "rejected": is_rejected,
                    "ok": is_rejected,
                }
            )

    return {
        "max_distance": threshold,
        "page_matches": page_matches,
        "answerable_total": answerable_total,
        "rejections": rejections,
        "unanswerable_total": unanswerable_total,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EduMind AI RAG accuracy.")
    parser.add_argument(
        "--live",
        metavar="FILENAME",
        help="Run live evaluation against Supabase + configured LLM for FILENAME.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Sweep MAX_DISTANCE candidates to help retune the threshold.",
    )
    args = parser.parse_args()

    questions = load_questions()
    offline = args.live is None
    mode_label = "offline fixture" if offline else f"live ({args.live})"

    if args.sweep:
        print(f"MAX_DISTANCE sweep [{mode_label}]:")
        for candidate in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
            summary = evaluate_questions(
                questions,
                filename=args.live,
                max_distance=candidate,
                offline=offline,
            )
            print(
                f"  MAX_DISTANCE={candidate:.2f} -> "
                f"Page match: {summary['page_matches']}/{summary['answerable_total']}, "
                f"Rejections: {summary['rejections']}/{summary['unanswerable_total']}"
            )
        print()

    result = evaluate_questions(questions, filename=args.live, offline=offline)
    print(f"Evaluation [{mode_label}] (MAX_DISTANCE={result['max_distance']})")
    print(
        f"Page match: {result['page_matches']}/{result['answerable_total']}, "
        f"Rejections: {result['rejections']}/{result['unanswerable_total']}"
    )


if __name__ == "__main__":
    main()
