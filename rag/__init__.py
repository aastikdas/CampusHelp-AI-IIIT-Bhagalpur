"""
RAG (Retrieval-Augmented Generation) package for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Phase 3 & 4 Deliverables:
- Embedding Engine & FAISS Vector Store
- Dense Semantic Retriever & Baseline Comparison
- Strict Institutional Prompt Builder
- Answer Safety Guardrails & Hallucination Auditing
- Gemini Generation with Offline / Diagnostic Fallback
"""

from rag.embeddings import EmbeddingEngine
from rag.vector_store import FAISSVectorStore
from rag.retriever import Retriever
from rag.prompt_builder import PromptBuilder
from rag.answer_guard import AnswerGuard
from rag.generator import GeminiGenerator

__all__ = [
    "EmbeddingEngine",
    "FAISSVectorStore",
    "Retriever",
    "PromptBuilder",
    "AnswerGuard",
    "GeminiGenerator",
]
