"""Retrieval-augmented generation pipeline for answering questions."""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

import config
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

_RATE_LIMIT_HINTS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "rate limit",
    "too many requests",
    "quota",
)
_AUTH_ERROR_HINTS = (
    "api_key_invalid",
    "invalid api key",
    "unauthorized",
    "permission_denied",
    "401",
    "403",
)
_CONNECTION_HINTS = (
    "connection refused",
    "failed to connect",
    "could not connect",
    "connecterror",
    "11434",
    "actively refused",
)


def _make_snippet(text: str, max_len: int = 240) -> str:
    """Return a clean single-line snippet capped at ``max_len`` characters."""
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def _raise_llm_error(exc: Exception) -> RuntimeError:
    """Translate common Ollama and Gemini errors into clear user-facing messages."""
    message = str(exc).lower()
    if any(h in message for h in _RATE_LIMIT_HINTS):
        return RuntimeError(
            "API rate limit reached (quota exceeded). Please wait a moment and try again."
        )
    if config.LLM_PROVIDER == "gemini" and any(h in message for h in _AUTH_ERROR_HINTS):
        return RuntimeError(
            "Invalid or unauthorized GEMINI_API_KEY. Check your .env file or environment variables."
        )
    if isinstance(exc, ConnectionError) or any(h in message for h in _CONNECTION_HINTS):
        return RuntimeError("Ollama is not running. Start Ollama and try again.")
    if "not found" in message and config.LLM_MODEL.lower() in message:
        return RuntimeError(
            f"LLM model '{config.LLM_MODEL}' is not pulled in Ollama. "
            f"Run `ollama pull {config.LLM_MODEL}` and try again."
        )
    return RuntimeError(f"LLM error: {exc}")


def _get_llm():
    """Build the chat model for the configured ``LLM_PROVIDER``."""
    provider = config.LLM_PROVIDER
    if provider == "gemini":
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your environment or .env file."
            )
        return ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL,
            google_api_key=config.GEMINI_API_KEY,
            temperature=0,
        )
    if provider == "ollama":
        return ChatOllama(
            model=config.LLM_MODEL,
            temperature=0,
            reasoning=False,
            num_ctx=8192,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Use 'ollama' or 'gemini'."
    )


def answer(
    question: str, filename: str | None = None, user_id: str | None = None
) -> dict:
    """Retrieve relevant chunks and generate a grounded answer with metadata citations.

    Returns ``{"answer": str, "sources": list[dict], "retrieved": list[dict]}``.
    Citations are always constructed from retrieved chunk metadata, never model output.
    If no chunk is within ``MAX_DISTANCE`` or the model replies ``NOT_FOUND``,
    returns ``"Information not found"`` with no sources.
    """
    question = question.strip()
    if not question:
        raise ValueError("Please enter a question.")

    max_distance = config.MAX_DISTANCE
    if user_id is None:
        chunks = search(question, filename)
    else:
        chunks = search(question, filename, user_id=user_id)
    retrieved = [
        {
            "file": chunk["file"],
            "page": chunk["page"],
            "distance": chunk["distance"],
            "within_threshold": chunk["distance"] <= max_distance,
        }
        for chunk in chunks
    ]

    relevant_chunks = [c for c in chunks if c["distance"] <= max_distance]
    if not relevant_chunks:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "retrieved": retrieved,
        }

    context = "\n\n---\n\n".join(chunk["text"] for chunk in relevant_chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    try:
        llm = _get_llm()
        response = llm.invoke(prompt)
    except (RuntimeError, ValueError):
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
