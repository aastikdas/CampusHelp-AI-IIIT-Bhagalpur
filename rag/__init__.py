"""
RAG (Retrieval-Augmented Generation) package for CampusHelp AI.
Contains embedding engine, FAISS vector store, semantic & baseline retrievers,
prompt engineering, and answer safety guardrails.
"""

from rag.embeddings import EmbeddingEngine
from rag.vector_store import FAISSVectorStore
from rag.retriever import Retriever

__all__ = ["EmbeddingEngine", "FAISSVectorStore", "Retriever"]
