"""
Reusable visual UI components for CampusHelp AI Streamlit Interface.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
"""

import streamlit as st
from config import config


def render_header() -> None:
    """Renders the top application branding banner and project metadata."""
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #1e3a8a, #0f172a); padding: 22px 26px; border-radius: 12px; margin-bottom: 20px; color: white; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
                <div>
                    <h1 style="margin: 0; font-size: 26px; font-weight: 700; color: #ffffff;">🏛️ {config.APP_TITLE}</h1>
                    <p style="margin: 6px 0 0 0; font-size: 14px; color: #93c5fd;">
                        {config.INSTITUTE_NAME} &bull; {config.COURSE_CODE}: {config.COURSE_NAME}
                    </p>
                </div>
                <div style="text-align: right; font-size: 12px; color: #cbd5e1; background: rgba(255,255,255,0.08); padding: 8px 14px; border-radius: 8px;">
                    <div><strong>Instructor:</strong> {config.INSTRUCTOR}</div>
                    <div><strong>Team:</strong> {', '.join(config.TEAM_MEMBERS)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Renders the official academic disclaimer banner."""
    st.warning(
        "⚠️ **Academic Prototype Disclaimer**: Answers are generated via Retrieval-Augmented Generation (RAG) "
        "grounded strictly in crawled IIIT Bhagalpur public documents. For official verification on fees, "
        "curriculum, or deadlines, consult the relevant institute administrative office or visit https://www.iiitbh.ac.in."
    )


def render_sidebar_status(index_loaded: bool = False, total_chunks: int = 0, total_docs: int = 0) -> None:
    """Renders the system health and vector index statistics in the sidebar."""
    st.sidebar.markdown("### 📊 System Status")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("Documents", total_docs)
    with col2:
        st.metric("Chunks", total_chunks)

    if index_loaded:
        st.sidebar.success("🟢 FAISS Vector Index: Active")
    else:
        st.sidebar.info("🟡 FAISS Vector Index: Ready to Build")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        **Pipeline Specs**:
        - **Embedding**: `{config.EMBEDDING_MODEL_NAME}`
        - **LLM**: `{config.GEMINI_MODEL}`
        - **Top-K**: `{config.TOP_K_RETRIEVAL}`
        - **Threshold**: `{config.SIMILARITY_THRESHOLD}`
        - **Semester**: `{config.SEMESTER}`
        """
    )

