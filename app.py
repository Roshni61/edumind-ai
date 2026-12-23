"""EduMind AI Streamlit application."""

import hashlib

import streamlit as st

from config import MAX_DISTANCE
from core.chunker import chunk_pages
from core.pdf_reader import extract_pages
from core.rag import answer
from core.vector_store import add_chunks, list_indexed_pdfs

st.set_page_config(page_title="EduMind AI", layout="wide")

st.title("EduMind AI")

st.session_state.setdefault("pages", [])
st.session_state.setdefault("chunks", [])
st.session_state.setdefault("pdf_key", None)
st.session_state.setdefault("pdf_name", None)
st.session_state.setdefault("pdf_error", None)
st.session_state.setdefault("chat_result", None)

tab_upload, tab_chat, tab_topics, tab_quiz, tab_progress = st.tabs(
    ["Upload", "Chat", "Topics", "Quiz", "Progress"]
)

with tab_upload:
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_key = (uploaded_file.name, hashlib.sha256(file_bytes).hexdigest())

        if file_key != st.session_state["pdf_key"]:
            st.session_state["pdf_key"] = file_key
            st.session_state["pdf_name"] = uploaded_file.name
            try:
                extracted_pages = extract_pages(file_bytes, uploaded_file.name)
                st.session_state["pages"] = extracted_pages
                st.session_state["chunks"] = chunk_pages(extracted_pages)
                st.session_state["pdf_error"] = None
            except ValueError as exc:
                st.session_state["pages"] = []
                st.session_state["chunks"] = []
                st.session_state["pdf_error"] = str(exc)

    if st.session_state["pdf_error"]:
        st.error(st.session_state["pdf_error"])

    pages = st.session_state["pages"]
    chunks = st.session_state["chunks"]
    if pages:
        page_count = len(pages)
        page_label = "1 page" if page_count == 1 else f"{page_count} pages"
        chunk_count = len(chunks)
        chunk_label = "1 chunk" if chunk_count == 1 else f"{chunk_count} chunks"
        st.success(
            f"Loaded **{st.session_state['pdf_name']}** — {page_label}, {chunk_label}"
        )

        if st.button("Index PDF"):
            with st.spinner("Indexing PDF..."):
                try:
                    indexed_count = add_chunks(chunks)
                    st.success(
                        f"Indexed {indexed_count} chunks from **{st.session_state['pdf_name']}**."
                    )
                except RuntimeError as exc:
                    st.error(str(exc))

        page_map = {entry["page"]: entry["text"] for entry in pages}
        selected_page = st.selectbox("Preview page", options=list(page_map.keys()))
        st.text_area(
            f"Page {selected_page}",
            value=page_map[selected_page],
            height=400,
            disabled=True,
        )

try:
    indexed_pdfs = list_indexed_pdfs()
except Exception as exc:
    indexed_pdfs = []
    sidebar_list_error = f"Could not load indexed PDFs: {exc}"
else:
    sidebar_list_error = None

with tab_chat:
    if not indexed_pdfs:
        st.info("Upload and index a PDF in the Upload tab to start chatting.")
    else:
        selected_pdf = st.selectbox(
            "Select PDF", options=indexed_pdfs, key="chat_pdf"
        )
        question = st.text_input(
            "Question",
            placeholder="Ask a question about the selected PDF...",
            key="chat_question",
        )
        debug_mode = st.toggle(
            "Debug: show retrieval distances", value=False, key="chat_debug"
        )
        if st.button("Ask", key="chat_ask"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Generating answer..."):
                    try:
                        st.session_state["chat_result"] = answer(
                            question, selected_pdf
                        )
                    except (RuntimeError, ValueError) as exc:
                        st.session_state["chat_result"] = None
                        st.error(str(exc))

        chat_result = st.session_state["chat_result"]
        if chat_result:
            st.subheader("Answer")
            st.write(chat_result["answer"])
            if chat_result["sources"]:
                st.subheader("Sources")
                for src in chat_result["sources"]:
                    st.markdown(f"**Source: {src['file']}, page {src['page']}**")
                    st.caption(src["snippet"])

            if debug_mode:
                st.subheader("Debug: Retrieval Distances")
                st.caption(f"MAX_DISTANCE = {MAX_DISTANCE}")
                retrieved = chat_result.get("retrieved", [])
                if retrieved:
                    for item in retrieved:
                        status = "kept" if item["within_threshold"] else "filtered out"
                        st.write(
                            f"- `{item['file']}`, page {item['page']} — "
                            f"distance `{item['distance']:.4f}` ({status})"
                        )
                else:
                    st.caption("No chunks retrieved.")

with tab_topics:
    st.write("Coming soon")

with tab_quiz:
    st.write("Coming soon")

with tab_progress:
    st.write("Coming soon")

with st.sidebar:
    st.header("Indexed PDFs")
    if sidebar_list_error:
        st.error(sidebar_list_error)
    if indexed_pdfs:
        for pdf_name in indexed_pdfs:
            st.write(f"- {pdf_name}")
    else:
        st.caption("No PDFs indexed yet.")
