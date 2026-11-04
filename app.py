"""
CampusHelp AI — IIIT Bhagalpur Helpdesk Chatbot
Main Application Entry Point (Streamlit Multi-View Interface).
"""

import streamlit as st
from config import config
from ui.components import inject_custom_css, render_disclaimer, render_header, render_sidebar_status
from ui.chat_view import render_chat_view
from admin.dashboard import render_admin_dashboard
from ingestion.download_manager import DownloadManager
from ingestion.chunker import TextChunker
from rag.vector_store import FAISSVectorStore

# Configure page layout and visual identity (forced light mode)
st.set_page_config(
    page_title="CampusHelp AI — IIIT Bhagalpur",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    # Inject production-grade light theme and solid black borders
    inject_custom_css()

    # Render persistent header
    render_header()

    # Load dynamic inventory, chunk, and index statistics
    dm = DownloadManager()
    chunker = TextChunker()
    vs = FAISSVectorStore()

    inv_df = dm.get_inventory()
    total_docs = len(inv_df) if not inv_df.empty else 0
    chunks = chunker.load_chunks()
    total_chunks = len(chunks) if chunks else 0
    index_loaded = vs.is_ready()

    # Sidebar Navigation with clean icons
    st.sidebar.markdown("### 🧭 Navigation")
    app_mode = st.sidebar.radio(
        "Select Portal View:",
        ["🎓 Student Helpdesk", "⚙️ Admin Dashboard"],
        index=0,
    )

    # Render system sidebar status
    render_sidebar_status(index_loaded=index_loaded, total_chunks=total_chunks, total_docs=total_docs)

    # VIEW 1: Student Helpdesk Chatbot
    if app_mode == "🎓 Student Helpdesk":
        render_disclaimer()
        render_chat_view()

    # VIEW 2: Admin & Pipeline Dashboard
    elif app_mode == "⚙️ Admin Dashboard":
        render_admin_dashboard()


if __name__ == "__main__":
    main()
