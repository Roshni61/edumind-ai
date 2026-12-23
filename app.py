"""EduMind AI Streamlit application."""

import streamlit as st

st.set_page_config(page_title="EduMind AI", layout="wide")

st.title("EduMind AI")

tab_upload, tab_chat, tab_topics, tab_quiz, tab_progress = st.tabs(
    ["Upload", "Chat", "Topics", "Quiz", "Progress"]
)

with tab_upload:
    st.write("Coming soon")

with tab_chat:
    st.write("Coming soon")

with tab_topics:
    st.write("Coming soon")

with tab_quiz:
    st.write("Coming soon")

with tab_progress:
    st.write("Coming soon")
