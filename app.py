"""
CampusHelp AI — IIIT Bhagalpur Helpdesk Chatbot
CS 474: Introduction to Deep Learning, Dr. Mehul Kumar, Autumn 2026.
Main Application Entry Point (Streamlit Multi-View Interface).
"""

import streamlit as st
from config import config
from ui.components import render_disclaimer, render_header, render_sidebar_status
from admin.dashboard import render_admin_dashboard
from ingestion.download_manager import DownloadManager
from ingestion.chunker import TextChunker

# Configure page layout and visual identity
st.set_page_config(
    page_title="CampusHelp AI — IIIT Bhagalpur",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    # Render persistent header
    render_header()

    # Load dynamic inventory and chunk counts
    dm = DownloadManager()
    chunker = TextChunker()
    inv_df = dm.get_inventory()
    total_docs = len(inv_df) if not inv_df.empty else 0
    chunks = chunker.load_chunks()
    total_chunks = len(chunks) if chunks else 0

    # Sidebar Navigation
    st.sidebar.title("🧭 Navigation")
    app_mode = st.sidebar.radio(
        "Select Portal View:",
        ["🎓 Student Chatbot", "⚙️ Admin & Pipeline Dashboard"],
        index=0,
    )

    # Render system sidebar status
    render_sidebar_status(index_loaded=False, total_chunks=total_chunks, total_docs=total_docs)

    # VIEW 1: Student Helpdesk Chatbot
    if app_mode == "🎓 Student Chatbot":
        render_disclaimer()

        st.subheader("💬 Ask About IIIT Bhagalpur")
        st.caption("Ask questions regarding courses, B.Tech curriculum, hostel guidelines, fees, or official forms.")

        # Quick Suggestion Chips
        st.markdown("**Suggested Quick Inquiries:**")
        chip_col1, chip_col2, chip_col3, chip_col4 = st.columns(4)

        with chip_col1:
            if st.button("📘 B.Tech CSE Curriculum"):
                st.session_state["quick_query"] = "Where can I find the B.Tech CSE curriculum and syllabus?"
        with chip_col2:
            if st.button("🏢 Hostel Rules & Facilities"):
                st.session_state["quick_query"] = "What are the hostel rules, mess facilities, and guidelines?"
        with chip_col3:
            if st.button("📝 Student Downloads"):
                st.session_state["quick_query"] = "Where can I download student leave, medical, or bonafide forms?"
        with chip_col4:
            if st.button("💰 Fee Structure & Payment"):
                st.session_state["quick_query"] = "What is the fee payment structure and refund policy?"

        # Chat Message History State
        if "messages" not in st.session_state:
            st.session_state["messages"] = [
                {
                    "role": "assistant",
                    "content": (
                        "Hello! I am **CampusHelp AI**, an official-document-grounded helpdesk assistant "
                        "for **IIIT Bhagalpur**.\n\n"
                        "I can answer questions regarding curriculum, hostels, ordinances, and forms grounded strictly "
                        "in official institute circulars. What would you like to know?"
                    ),
                    "sources": [],
                }
            ]

        # Display conversational chat history
        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("📌 Official Sources Cited"):
                        for src in msg["sources"]:
                            st.markdown(f"- **{src.get('title', 'Document')}** (Page {src.get('page', '1')}) — [Official Link]({src.get('url', '#')})")

        # Chat input handling
        prefill_query = st.session_state.pop("quick_query", None)
        user_query = st.chat_input("Ask a question about IIIT Bhagalpur...") or prefill_query

        if user_query:
            # Append user message
            st.session_state["messages"].append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # Simulated Phase 2 response with corpus awareness
            with st.chat_message("assistant"):
                response_text = (
                    f"**CampusHelp AI Pipeline (Phase 2 Ingested)**\n\n"
                    f"Received query: *\"{user_query}\"*\n\n"
                    f"The corpus currently has **{total_docs} verified official documents** and "
                    f"**{total_chunks} sliding-window chunks** ready in the inventory.\n\n"
                    f"In **Phase 3** (Aastik Das), the FAISS vector index with `all-MiniLM-L6-v2` dense embeddings "
                    f"will be connected to enable real-time semantic search over these chunks!"
                )
                st.markdown(response_text)
                st.session_state["messages"].append({"role": "assistant", "content": response_text, "sources": []})

        # Clear Chat History Button
        st.markdown("---")
        if st.button("🗑️ Clear Conversation"):
            st.session_state["messages"] = []
            st.rerun()

    # VIEW 2: Admin & Pipeline Dashboard
    elif app_mode == "⚙️ Admin & Pipeline Dashboard":
        render_admin_dashboard()


if __name__ == "__main__":
    main()


