"""Retrieval-augmented generation pipeline for answering questions."""

from langchain_ollama import ChatOllama

from config import LLM_MODEL, MAX_DISTANCE
from core.vector_store import search

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = "Information not found"

PROMPT_TEMPLATE = """Answer the question using ONLY the context below.
If the answer is not contained in the context, reply exactly: NOT_FOUND
Do not use outside knowledge and do not include citations.

Context:
{context}

Question: {question}
Answer:"""


def _make_snippet(text: str, max_len: int = 240) -> str:
    """Return a clean single-line snippet capped at ``max_len`` characters."""
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def _raise_llm_error(exc: Exception) -> RuntimeError:
    """Translate common Ollama connection or model errors into clear messages."""
    message = str(exc).lower()
    connection_hints = (
        "connection refused",
        "failed to connect",
        "could not connect",
        "connecterror",
        "11434",
        "actively refused",
    )
    if isinstance(exc, ConnectionError) or any(h in message for h in connection_hints):
        return RuntimeError("Ollama is not running. Start Ollama and try again.")
    if "not found" in message and LLM_MODEL.lower() in message:
        return RuntimeError(
            f"LLM model '{LLM_MODEL}' is not pulled in Ollama. "
            f"Run `ollama pull {LLM_MODEL}` and try again."
        )
    return RuntimeError(f"LLM error: {exc}")


def answer(question: str, filename: str | None = None) -> dict:
    """Retrieve relevant chunks and generate a grounded answer with metadata citations.

    Returns ``{"answer": str, "sources": list[dict], "retrieved": list[dict]}``.
    Citations are always constructed from retrieved chunk metadata, never model output.
    If no chunk is within ``MAX_DISTANCE`` or the model replies ``NOT_FOUND``,
    returns ``"Information not found"`` with no sources.
    """
    question = question.strip()
    if not question:
        raise ValueError("Please enter a question.")

    chunks = search(question, filename)
    retrieved = [
        {
            "file": chunk["file"],
            "page": chunk["page"],
            "distance": chunk["distance"],
            "within_threshold": chunk["distance"] <= MAX_DISTANCE,
        }
        for chunk in chunks
    ]

    relevant_chunks = [c for c in chunks if c["distance"] <= MAX_DISTANCE]
    if not relevant_chunks:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "retrieved": retrieved,
        }

    context = "\n\n---\n\n".join(chunk["text"] for chunk in relevant_chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    try:
        llm = ChatOllama(
            model=LLM_MODEL,
            temperature=0,
            reasoning=False,
            num_ctx=8192,
        )
        response = llm.invoke(prompt)
    except RuntimeError:
        raise
    except Exception as exc:
        raise _raise_llm_error(exc) from exc

    answer_text = str(response.content).strip()
    if answer_text.strip(" .\"'`") == NOT_FOUND_TOKEN:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "retrieved": retrieved,
        }

    sources = [
        {
            "file": chunk["file"],
            "page": chunk["page"],
            "snippet": _make_snippet(chunk["text"]),
        }
        for chunk in relevant_chunks
    ]
    return {"answer": answer_text, "sources": sources, "retrieved": retrieved}
