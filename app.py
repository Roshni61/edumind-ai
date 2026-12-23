"""EduMind AI Streamlit application."""

import hashlib

import streamlit as st

from core.chunker import chunk_pages
from core.pdf_reader import extract_pages

st.set_page_config(page_title="EduMind AI", layout="wide")

st.title("EduMind AI")

st.session_state.setdefault("pages", [])
st.session_state.setdefault("chunks", [])
st.session_state.setdefault("pdf_key", None)
st.session_state.setdefault("pdf_name", None)
st.session_state.setdefault("pdf_error", None)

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

        page_map = {entry["page"]: entry["text"] for entry in pages}
        selected_page = st.selectbox("Preview page", options=list(page_map.keys()))
        st.text_area(
            f"Page {selected_page}",
            value=page_map[selected_page],
            height=400,
            disabled=True,
        )

with tab_chat:
    st.write("Coming soon")

with tab_topics:
    st.write("Coming soon")

with tab_quiz:
    st.write("Coming soon")

with tab_progress:
    st.write("Coming soon")
