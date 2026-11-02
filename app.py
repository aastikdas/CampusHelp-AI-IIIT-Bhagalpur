"""
CampusHelp AI — IIIT Bhagalpur Helpdesk Chatbot
CS 474: Introduction to Deep Learning, Dr. Mehul Kumar, Autumn 2026.
Main Application Entry Point (Streamlit Multi-View Interface).
"""

import streamlit as st
from config import config
from ui.components import render_disclaimer, render_header, render_sidebar_status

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

    # Sidebar Navigation
    st.sidebar.title("🧭 Navigation")
    app_mode = st.sidebar.radio(
        "Select Portal View:",
        ["🎓 Student Chatbot", "⚙️ Admin & Pipeline Dashboard"],
        index=0,
    )

    # Render system sidebar status
    render_sidebar_status(index_loaded=False, total_chunks=0, total_docs=0)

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

            # Simulated Phase 1 response placeholder (connected to RAG in Phase 3/4)
            with st.chat_message("assistant"):
                response_text = (
                    f"**CampusHelp AI Pipeline Standby**\n\n"
                    f"Received query: *\"{user_query}\"*\n\n"
                    f"The project is currently in **Phase 1** (Scaffolding & Crawler Discovery). "
                    f"The document ingestion pipeline (Phase 2) and FAISS vector index (Phase 3) "
                    f"will connect this interface to real-time grounded generation."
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
        st.subheader("⚙️ Administrator & Pipeline Dashboard")
        st.caption("Manage document ingestion, crawl discovery, index synchronization, and evaluation reports.")

        admin_tabs = st.tabs(["🌐 Crawler Discovery", "📂 Document Management", "📈 Evaluation & Reports"])

        with admin_tabs[0]:
            st.markdown("#### 🌐 IIIT Bhagalpur Web Crawler Discovery")
            st.write(f"**Target Host**: `{config.BASE_URL}` (Polite Crawl Delay: {config.CRAWL_DELAY_SECONDS}s)")

            if st.button("🔍 Run Dry-Run URL Discovery"):
                with st.spinner("Inspecting seed URLs and robots.txt..."):
                    from crawler.discover import URLDiscoverer
                    discoverer = URLDiscoverer()
                    items = discoverer.dry_run(max_pages=20)
                    discoverer.save_discovery_report()
                    st.success(f"Discovered {len(items)} public resources across IIIT Bhagalpur!")
                    st.dataframe(items, use_container_width=True)

        with admin_tabs[1]:
            st.markdown("#### 📂 Manual Document Ingestion")
            st.info("Phase 2 will enable manual PDF file uploads, PyMuPDF page-by-page extraction, and sliding-window chunking.")

        with admin_tabs[2]:
            st.markdown("#### 📈 Deep Learning Evaluation & Ablations")
            st.info("Phase 5 will display the 200 Q&A benchmark metrics (Hit@K, Hallucination Rate, Refusal Accuracy) and ablation graphs.")


if __name__ == "__main__":
    main()

