"""
Student Chatbot Interface for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Phase 4: Full Neural RAG Integration, Answer Safety Guardrails, Citation Verification, and Offline Fallback.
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
    """Renders the interactive student helpdesk chat interface with end-to-end RAG."""
    st.subheader("💬 Student Helpdesk Chatbot")
    st.caption("Ask questions regarding courses, B.Tech curriculum, hostel guidelines, fees, or official forms.")

    retriever = get_retriever()
    generator = get_generator()
    answer_guard = get_answer_guard()

    # System Status Banner in Expander or Caption
    online_status = "🟢 Gemini Neural LLM: Connected" if generator.is_online() else "🟡 Grounded Diagnostic Mode: Active (Offline Fallback)"
    st.caption(f"{online_status} &bull; Embedding: `{config.EMBEDDING_MODEL_NAME}` &bull; Index: FAISS FlatIP &bull; Top-K: `{config.TOP_K_RETRIEVAL}`")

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
                    "I am powered by **Retrieval-Augmented Generation (RAG)** with dense vector search "
                    "and strict **institutional safety guardrails**. Ask any question regarding curriculum, "
                    "hostel rules, academic ordinances, or admissions!"
                ),
                "sources": [],
                "scores": [],
                "audit": None,
            }
        ]

    # Display conversational chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Render Guardrail Audit Badge if available
            audit = msg.get("audit")
            if audit:
                with st.expander("🛡️ Answer Safety & Citation Audit"):
                    a_col1, a_col2, a_col3 = st.columns(3)
                    with a_col1:
                        c_info = audit.get("citation_audit", {})
                        if c_info.get("is_valid", True):
                            st.success(f"✅ Citations Valid ({len(c_info.get('valid_citations', []))})")
                        else:
                            st.warning(f"⚠️ Hallucinated Citations: {c_info.get('hallucinated_citations')}")
                    with a_col2:
                        h_info = audit.get("hallucination_audit", {})
                        risk = h_info.get("risk_level", "LOW")
                        if risk == "LOW":
                            st.success("🟢 Factual Risk: LOW")
                        elif risk == "MEDIUM":
                            st.warning("🟡 Factual Risk: MEDIUM")
                        else:
                            st.error("🔴 Factual Risk: HIGH")
                    with a_col3:
                        r_info = audit.get("recency_audit", {})
                        st.info(f"📅 {r_info.get('recency_label', 'Verified Session')}")

            # Sources expander
            if msg.get("sources"):
                with st.expander(f"📌 Official Sources & Evidentiary Chunks ({len(msg['sources'])} retrieved)"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        score = src.get("score", 0.0)
                        score_badge = f"`Score: {score:.3f}`"
                        st.markdown(
                            f"**[Doc-{idx}] {src.get('title', 'Document')}** (Page {src.get('page', 1)}) — {score_badge}\n\n"
                            f"> *\"{src.get('snippet', '')}\"*\n\n"
                            f"🔗 [Verify Official Document]({src.get('url', config.BASE_URL)})\n---"
                        )

            # Mid-term comparison expander
            if msg.get("comparison"):
                with st.expander("🔬 Architecture Comparison: Semantic Dense vs Keyword Baseline"):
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
            with st.spinner("Retrieving official documents & synthesizing grounded answer..."):
                # Step 1: Semantic Dense Retrieval
                retrieved_chunks = retriever.retrieve(user_query, top_k=config.TOP_K_RETRIEVAL)
                comparison = retriever.compare_semantic_vs_baseline(user_query, top_k=3)

                # Step 2: Format sources for citation display
                sources = []
                for c in retrieved_chunks:
                    sources.append({
                        "title": c.get("document_title", "Document"),
                        "page": c.get("page_number", 1),
                        "url": c.get("source_url", config.BASE_URL),
                        "score": round(float(c.get("score", 0.0)), 3),
                        "snippet": c.get("text", "")[:240].strip() + "...",
                    })

                # Step 3: Grounded LLM Generation with Answer Guardrails
                gen_result = generator.generate(user_query, retrieved_chunks)
                assistant_reply = gen_result["answer"]
                guard_audit = gen_result.get("guard_audit")

                # Step 4: Render Assistant Response
                st.markdown(assistant_reply)

                # Render Guardrail Audit Badge
                if guard_audit:
                    with st.expander("🛡️ Answer Safety & Citation Audit"):
                        a_col1, a_col2, a_col3 = st.columns(3)
                        with a_col1:
                            c_info = guard_audit.get("citation_audit", {})
                            if c_info.get("is_valid", True):
                                st.success(f"✅ Citations Valid ({len(c_info.get('valid_citations', []))})")
                            else:
                                st.warning(f"⚠️ Hallucinated Citations: {c_info.get('hallucinated_citations')}")
                        with a_col2:
                            h_info = guard_audit.get("hallucination_audit", {})
                            risk = h_info.get("risk_level", "LOW")
                            if risk == "LOW":
                                st.success("🟢 Factual Risk: LOW")
                            elif risk == "MEDIUM":
                                st.warning("🟡 Factual Risk: MEDIUM")
                            else:
                                st.error("🔴 Factual Risk: HIGH")
                        with a_col3:
                            r_info = guard_audit.get("recency_audit", {})
                            st.info(f"📅 {r_info.get('recency_label', 'Verified Session')}")

                # Render Sources Expander
                if sources:
                    with st.expander(f"📌 Official Sources & Evidentiary Chunks ({len(sources)} retrieved)"):
                        for idx, src in enumerate(sources, start=1):
                            st.markdown(
                                f"**[Doc-{idx}] {src['title']}** (Page {src['page']}) — `Score: {src['score']}`\n\n"
                                f"> *\"{src['snippet']}\"*\n\n"
                                f"🔗 [Verify Official Document]({src['url']})\n---"
                            )

                # Render Comparison Expander
                if comparison:
                    with st.expander("🔬 Architecture Comparison: Semantic Dense vs Keyword Baseline"):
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

                # Save to session history
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": assistant_reply,
                    "sources": sources,
                    "comparison": comparison,
                    "audit": guard_audit,
                })

    # Clear Chat History Button
    st.markdown("---")
    if st.button("🗑️ Clear Conversation"):
        st.session_state["messages"] = []
        st.rerun()
