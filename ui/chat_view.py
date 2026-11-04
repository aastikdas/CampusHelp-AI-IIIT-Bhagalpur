"""
Student Chatbot Interface for CampusHelp AI.
Production-grade academic interface with 16px rounded borders,
generous padding, and explicit avatars.
"""

import streamlit as st
from config import config
from rag.retriever import Retriever
from rag.generator import GeminiGenerator
from rag.answer_guard import AnswerGuard
from rag.prompt_builder import PromptBuilder


def get_retriever() -> Retriever:
    """Singleton getter for Retriever cached across Streamlit reruns."""
    if "retriever_instance" not in st.session_state:
        st.session_state["retriever_instance"] = Retriever()
    return st.session_state["retriever_instance"]


def get_generator() -> GeminiGenerator:
    """Singleton getter for GeminiGenerator cached across Streamlit reruns."""
    if "generator_instance" not in st.session_state:
        st.session_state["generator_instance"] = GeminiGenerator()
    return st.session_state["generator_instance"]


def get_answer_guard() -> AnswerGuard:
    """Singleton getter for AnswerGuard cached across Streamlit reruns."""
    if "guard_instance" not in st.session_state:
        st.session_state["guard_instance"] = AnswerGuard()
    return st.session_state["guard_instance"]


def render_chat_view():
    """Renders the friendly, grounded student helpdesk chat interface."""
    st.subheader("💬 Student Helpdesk")
    st.caption("Ask questions regarding courses, B.Tech curriculum, hostel guidelines, fees, or campus policies.")

    retriever = get_retriever()
    generator = get_generator()
    answer_guard = get_answer_guard()

    # System Status Indicator
    status_label = "🟢 Online (Gemini Connected)" if generator.is_online() else "🟡 Active (Local Knowledge Base)"
    st.caption(f"{status_label} &bull; Knowledge Base: IIIT Bhagalpur Official Records &bull; Top-K: `{config.TOP_K_RETRIEVAL}`")

    # Common quick inquiries with friendly icons
    st.markdown("**Common Questions:**")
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
                    "Hello! Welcome to the **IIIT Bhagalpur Campus Helpdesk**.\n\n"
                    "I am here to assist you with questions regarding B.Tech curricula, fee structures, "
                    "hostel guidelines, attendance requirements, and academic ordinances. "
                    "Feel free to ask any question or select from the common queries above!"
                ),
                "sources": [],
                "scores": [],
                "audit": None,
            }
        ]

    # Display conversational chat history with explicit avatars
    for msg in st.session_state["messages"]:
        avatar_icon = "👤" if msg["role"] == "user" else "🏛️"
        with st.chat_message(msg["role"], avatar=avatar_icon):
            st.markdown(msg["content"])

            # Render Referenced Documents expander
            if msg.get("sources"):
                with st.expander(f"📌 Referenced Documents ({len(msg['sources'])})"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        score = src.get("score", 0.0)
                        st.markdown(
                            f"**Document {idx}: {src.get('title', 'Document')}** (Page {src.get('page', 1)}) — `Score: {score:.3f}`\n\n"
                            f"> \"{src.get('snippet', '')}\"\n\n"
                            f"🔗 [View Official Document]({src.get('url', config.BASE_URL)})\n\n---"
                        )

            # Baseline model comparison expander
            if msg.get("comparison"):
                with st.expander("🔬 Retrieval Comparison: Dense Vector Search vs Keyword Search"):
                    comp = msg["comparison"]
                    c_col1, c_col2 = st.columns(2)
                    with c_col1:
                        st.markdown("**Dense Semantic Retrieval (FAISS)**")
                        for item in comp.get("semantic_retrieval", []):
                            st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                    with c_col2:
                        st.markdown("**Keyword Search Baseline (BM25)**")
                        baseline_items = comp.get("baseline_keyword_search", [])
                        if baseline_items:
                            for item in baseline_items:
                                st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                        else:
                            st.write("No direct keyword match found.")

    # Chat input handling
    prefill_query = st.session_state.pop("quick_query", None)
    user_query = st.chat_input("Enter your query...") or prefill_query

    if user_query:
        st.session_state["messages"].append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)

        with st.chat_message("assistant", avatar="🏛️"):
            with st.spinner("Searching records..."):
                retrieved_chunks = retriever.retrieve(user_query, top_k=config.TOP_K_RETRIEVAL)
                comparison = retriever.compare_semantic_vs_baseline(user_query, top_k=3)

                sources = []
                for c in retrieved_chunks:
                    sources.append({
                        "title": c.get("document_title", "Document"),
                        "page": c.get("page_number", 1),
                        "url": c.get("source_url", config.BASE_URL),
                        "score": round(float(c.get("score", 0.0)), 3),
                        "snippet": c.get("text", "")[:240].strip() + "...",
                    })

                gen_result = generator.generate(user_query, retrieved_chunks)
                assistant_reply = gen_result["answer"]
                guard_audit = gen_result.get("guard_audit")

                st.markdown(assistant_reply)

                if sources and not generator.is_greeting(user_query):
                    with st.expander(f"📌 Referenced Documents ({len(sources)})"):
                        for idx, src in enumerate(sources, start=1):
                            st.markdown(
                                f"**Document {idx}: {src['title']}** (Page {src['page']}) — `Score: {src['score']}`\n\n"
                                f"> \"{src['snippet']}\"\n\n"
                                f"🔗 [View Official Document]({src['url']})\n\n---"
                            )

                if comparison and not generator.is_greeting(user_query):
                    with st.expander("🔬 Retrieval Comparison: Dense Vector Search vs Keyword Search"):
                        c_col1, c_col2 = st.columns(2)
                        with c_col1:
                            st.markdown("**Dense Semantic Retrieval (FAISS)**")
                            for item in comparison.get("semantic_retrieval", []):
                                st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                        with c_col2:
                            st.markdown("**Keyword Search Baseline (BM25)**")
                            baseline_items = comparison.get("baseline_keyword_search", [])
                            if baseline_items:
                                for item in baseline_items:
                                    st.markdown(f"- **{item['title']}** (P.{item['page']}) `Score: {item['score']}`\n  *{item['snippet']}*")
                            else:
                                st.write("No direct keyword match found.")

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": assistant_reply,
                    "sources": sources if not generator.is_greeting(user_query) else [],
                    "comparison": comparison if not generator.is_greeting(user_query) else None,
                    "audit": guard_audit,
                })

    # Clear Chat History Button with icon
    st.markdown("---")
    if st.button("🗑️ Clear Conversation"):
        st.session_state["messages"] = []
        st.rerun()
