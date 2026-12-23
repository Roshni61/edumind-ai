"""Retrieval-augmented generation pipeline for answering questions."""

from langchain_ollama import ChatOllama

from config import LLM_MODEL
from core.vector_store import search

PROMPT_TEMPLATE = """Answer the question using ONLY the context below.
If the answer is not contained in the context, reply: "I don't know based on the provided document."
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

    Returns ``{"answer": str, "sources": [{"file", "page", "snippet"}, ...]}``.
    Citations are always constructed from retrieved chunk metadata, never model output.
    """
    question = question.strip()
    if not question:
        raise ValueError("Please enter a question.")

    chunks = search(question, filename)
    if not chunks:
        return {
            "answer": "I could not find relevant information in the selected document.",
            "sources": [],
        }

    context = "\n\n---\n\n".join(chunk["text"] for chunk in chunks)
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
    sources = [
        {
            "file": chunk["file"],
            "page": chunk["page"],
            "snippet": _make_snippet(chunk["text"]),
        }
        for chunk in chunks
    ]
    return {"answer": answer_text, "sources": sources}
