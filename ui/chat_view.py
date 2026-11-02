"""
Student Chatbot Interface for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Phase 3: Dense Semantic FAISS Retrieval, Confidence Scoring, and Baseline Comparison.
"""

import streamlit as st
from config import config
from rag.retriever import Retriever


def get_retriever() -> Retriever:
    """Singleton getter for Retriever cached across Streamlit reruns."""
    if "retriever_instance" not in st.session_state:
        st.session_state["retriever_instance"] = Retriever()
    return st.session_state["retriever_instance"]


def render_chat_view():
    """Renders the interactive student helpdesk chat interface."""
    st.subheader("💬 Student Helpdesk Chatbot")
    st.caption("Ask questions regarding courses, B.Tech curriculum, hostel guidelines, fees, or official forms.")

    retriever = get_retriever()

    # Quick Suggestion Chips
    st.markdown("**Suggested Quick Inquiries:**")
    chip_col1, chip_col2, chip_col3, chip_col4 = st.columns(4)

    with chip_col1:
        if st.button("📘 B.Tech CSE Curriculum"):
            st.session_state["quick_query"] = "Where can I find the B.Tech CSE curriculum and syllabus?"
    with chip_col2:
        if st.button("🏢 Hostel Rules & Mess"):
            st.session_state["quick_query"] = "What are the hostel rules, mess facilities, and disciplinary guidelines?"
    with chip_col3:
        if st.button("⚖️ 75% Attendance Rule"):
            st.session_state["quick_query"] = "What is the mandatory attendance requirement and condonation policy?"
    with chip_col4:
        if st.button("💰 Fee Structure & Payment"):
            st.session_state["quick_query"] = "What is the tuition fee structure, payment mode, and remission policy?"

    # Chat Message History State
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am **CampusHelp AI**, an official-document-grounded helpdesk assistant "
                    "for **IIIT Bhagalpur**.\n\n"
                    "I am powered by **Dense Semantic Retrieval** (`all-MiniLM-L6-v2`) and **FAISS Vector Search**. "
                    "Ask any question regarding curriculum, hostel rules, academic ordinances, or admissions!"
                ),
                "sources": [],
                "scores": [],
            }
        ]

    # Display conversational chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📌 Sources & Evidentiary Chunks ({len(msg['sources'])} retrieved)"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        score = src.get("score", 0.0)
                        score_badge = f"`Score: {score:.3f}`"
                        st.markdown(
                            f"**{idx}. {src.get('title', 'Document')}** (Page {src.get('page', 1)}) — {score_badge}\n\n"
                            f"> *\"{src.get('snippet', '')}\"*\n\n"
                            f"🔗 [Verify Official Document]({src.get('url', config.BASE_URL)})\n---"
                        )
            if msg.get("comparison"):
                with st.expander("🔬 Mid-Term Review: Semantic Dense vs Keyword Baseline"):
                    comp = msg["comparison"]
                    c_col1, c_col2 = st.columns(2)
                    with c_col1:
                        st.markdown("**Proposed: Dense FAISS Retrieval**")
                        for item in comp.get("semantic_retrieval", []):
                            st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                    with c_col2:
                        st.markdown("**Baseline: Sparse Keyword Search**")
                        baseline_items = comp.get("baseline_keyword_search", [])
                        if baseline_items:
                            for item in baseline_items:
                                st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                        else:
                            st.write("No keyword overlap matches found.")

    # Chat input handling
    prefill_query = st.session_state.pop("quick_query", None)
    user_query = st.chat_input("Ask a question about IIIT Bhagalpur...") or prefill_query

    if user_query:
        # Append and display user message
        st.session_state["messages"].append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching official IIIT Bhagalpur vector index..."):
                # Semantic search
                retrieved_chunks = retriever.retrieve(user_query, top_k=config.TOP_K_RETRIEVAL)
                comparison = retriever.compare_semantic_vs_baseline(user_query, top_k=3)

                sources = []
                for c in retrieved_chunks:
                    sources.append({
                        "title": c["document_title"],
                        "page": c["page_number"],
                        "url": c["source_url"],
                        "score": round(c["score"], 3),
                        "snippet": c["text"][:240].strip() + "...",
                    })

                if retrieved_chunks:
                    top_match = retrieved_chunks[0]
                    # Present the retrieved official evidence
                    assistant_reply = (
                        f"Based on the official **IIIT Bhagalpur** documents retrieved from the vector store:\n\n"
                        f"{top_match['text']}\n\n"
                        f"---\n"
                        f"*(Retrieved via FAISS `IndexFlatIP` with Cosine Similarity confidence: `{top_match['score']:.3f}`). "
                        f"See below for all cited source pages and baseline comparisons.*"
                    )
                else:
                    assistant_reply = (
                        "I could not find reliable information about this in the currently indexed IIIT Bhagalpur documents. "
                        "Please check the official website (https://www.iiitbh.ac.in) or contact the relevant institute office."
                    )

                st.markdown(assistant_reply)

                # Expandable citations
                if sources:
                    with st.expander(f"📌 Sources & Evidentiary Chunks ({len(sources)} retrieved)"):
                        for idx, src in enumerate(sources, start=1):
                            st.markdown(
                                f"**{idx}. {src['title']}** (Page {src['page']}) — `Score: {src['score']}`\n\n"
                                f"> *\"{src['snippet']}\"*\n\n"
                                f"🔗 [Verify Official Document]({src['url']})\n---"
                            )

                # Comparison expander for Mid-Term Review demonstration
                if comparison:
                    with st.expander("🔬 Mid-Term Review: Semantic Dense vs Keyword Baseline"):
                        c_col1, c_col2 = st.columns(2)
                        with c_col1:
                            st.markdown("**Proposed: Dense FAISS Retrieval**")
                            for item in comparison.get("semantic_retrieval", []):
                                st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                        with c_col2:
                            st.markdown("**Baseline: Sparse Keyword Search**")
                            baseline_items = comparison.get("baseline_keyword_search", [])
                            if baseline_items:
                                for item in baseline_items:
                                    st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                            else:
                                st.write("No keyword overlap matches found.")

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": assistant_reply,
                    "sources": sources,
                    "comparison": comparison,
                })

    # Clear Chat History Button
    st.markdown("---")
    if st.button("🗑️ Clear Conversation"):
        st.session_state["messages"] = []
        st.rerun()
