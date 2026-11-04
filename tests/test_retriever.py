# Unit tests for FAISS Vector Store, Embeddings, and Semantic Retriever.
import numpy as np
from rag.embeddings import EmbeddingEngine
from rag.retriever import Retriever
from rag.vector_store import FAISSVectorStore


def test_embedding_engine_output():
    engine = EmbeddingEngine()
    vec = engine.embed_text("Attendance rules and grading policy")

    assert isinstance(vec, np.ndarray)
    assert vec.shape == (384,)
    # Verify L2 normalization: norm should be approximately 1.0
    norm = np.linalg.norm(vec)
    assert np.isclose(norm, 1.0, atol=1e-3)


def test_faiss_vector_store_persistence():
    store = FAISSVectorStore()
    assert store.is_ready() is True
    assert store.index.ntotal >= 1
    assert len(store.metadata) == store.index.ntotal


def test_semantic_retriever_query():
    retriever = Retriever()
    query = "What is the mandatory attendance requirement?"
    results = retriever.retrieve(query, top_k=3, threshold=0.35)

    assert len(results) > 0
    top = results[0]
    assert "score" in top
    assert top["score"] >= 0.35
    assert "text" in top
    assert "document_title" in top


def test_baseline_keyword_search():
    retriever = Retriever()
    query = "attendance grading"
    matches = retriever.baseline_keyword_search(query, top_k=3)

    assert isinstance(matches, list)
    if matches:
        assert matches[0]["score"] > 0.0
