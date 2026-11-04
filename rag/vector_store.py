"""
FAISS Vector Store Manager for CampusHelp AI.
Uses FAISS CPU IndexFlatIP with L2-normalized vectors for exact cosine similarity search.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from config import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """Manages local FAISS index persistence, vector search, and metadata synchronization."""

    def __init__(self, dimension: int = 384, index_path: Optional[Path] = None, meta_path: Optional[Path] = None):
        self.dimension = dimension
        self.index_path = Path(index_path or config.FAISS_INDEX_PATH)
        self.meta_path = Path(meta_path or config.CHUNKS_META_PATH)

        # Index and metadata state
        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: List[Dict[str, Any]] = []

        # Attempt automatic loading if persistent files exist
        if self.index_path.exists() and self.meta_path.exists():
            self.load()

    def is_ready(self) -> bool:
        """Returns True if index is loaded and populated with vectors."""
        return self.index is not None and self.index.ntotal > 0 and len(self.metadata) == self.index.ntotal

    def build_from_chunks(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """
        Builds a new FAISS IndexFlatIP from extracted text chunks and their normalized embeddings.
        Inner Product (IP) on normalized vectors is mathematically identical to Cosine Similarity.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunk count ({len(chunks)}) does not match embeddings count ({len(embeddings)})")

        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension ({embeddings.shape[1]}) does not match index dimension ({self.dimension})")

        logger.info("Initializing new FAISS IndexFlatIP (dim=%d)...", self.dimension)
        # IndexFlatIP performs exact brute-force inner product search (fast and exact for < 100,000 vectors)
        new_index = faiss.IndexFlatIP(self.dimension)

        # Ensure float32 and add to index
        emb_f32 = np.ascontiguousarray(embeddings, dtype=np.float32)
        new_index.add(emb_f32)

        self.index = new_index
        self.metadata = list(chunks)
        logger.info("Successfully indexed %d chunks in FAISS.", self.index.ntotal)

    def save(self) -> Tuple[str, str]:
        """Persists the FAISS index and chunk metadata to disk."""
        if not self.is_ready():
            raise RuntimeError("Cannot save uninitialized or empty FAISS vector store.")

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Saving FAISS index to: %s", self.index_path)
        faiss.write_index(self.index, str(self.index_path))

        logger.info("Saving chunk metadata to: %s", self.meta_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

        return str(self.index_path), str(self.meta_path)

    def load(self) -> bool:
        """Loads persistent FAISS index and chunk metadata from disk."""
        if not self.index_path.exists() or not self.meta_path.exists():
            logger.info("Persistent index or metadata not found at %s. Waiting for build.", self.index_path)
            return False

        try:
            logger.info("Loading FAISS index from: %s", self.index_path)
            self.index = faiss.read_index(str(self.index_path))

            logger.info("Loading chunk metadata from: %s", self.meta_path)
            with open(self.meta_path, "rb") as f:
                self.metadata = pickle.load(f)

            if self.index.ntotal != len(self.metadata):
                logger.warning(
                    "Index vector count (%d) does not match metadata length (%d). Rebuild recommended.",
                    self.index.ntotal,
                    len(self.metadata),
                )

            logger.info("FAISS vector store loaded successfully (%d vectors).", self.index.ntotal)
            return True
        except Exception as err:
            logger.error("Failed to load FAISS index: %s", err)
            self.index = None
            self.metadata = []
            return False

    def build_index_from_processed_chunks(self) -> int:
        """Loads chunks from chunks.json, generates embeddings, and saves FAISS index."""
        from ingestion.chunker import TextChunker
        from rag.embeddings import EmbeddingEngine
        chunker = TextChunker()
        chunks = chunker.load_chunks()
        if not chunks:
            logger.warning("No chunks found to index.")
            return 0
        texts = [c["text"] for c in chunks]
        embedder = EmbeddingEngine()
        embeddings = embedder.embed_chunks(texts)
        self.build_from_chunks(chunks, embeddings)
        self.save()
        logger.info("FAISS vector index rebuilt and saved with %d vectors.", self.index.ntotal)
        return self.index.ntotal

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Searches the FAISS index with a normalized query vector.
        Returns top_k nearest neighbors with cosine similarity scores and metadata.
        """
        if not self.is_ready():
            logger.warning("Search invoked on unready FAISS vector store.")
            return []

        # Ensure correct shape and float32 contiguous array
        q_vec = np.ascontiguousarray(query_vector, dtype=np.float32)
        if len(q_vec.shape) == 1:
            q_vec = np.expand_dims(q_vec, axis=0)

        top_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q_vec, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.metadata):
                continue

            chunk_meta = self.metadata[idx]
            results.append({
                "rank": rank,
                "score": float(score),  # Cosine similarity in range [-1.0, 1.0]
                "chunk_id": chunk_meta.get("chunk_id", f"chunk_{idx}"),
                "text": chunk_meta.get("text", ""),
                "document_title": chunk_meta.get("document_title", "Official Circular"),
                "source_url": chunk_meta.get("source_url", config.BASE_URL),
                "page_number": chunk_meta.get("page_number", 1),
                "total_pages": chunk_meta.get("total_pages", 1),
                "category": chunk_meta.get("category", "General"),
                "metadata": chunk_meta,
            })

        return results

    def get_stats(self) -> Dict[str, Any]:
        """Returns diagnostic statistics about the vector store."""
        return {
            "status": "Active" if self.is_ready() else "Not Ready",
            "total_vectors": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "index_type": "IndexFlatIP (Cosine Similarity via Inner Product)",
            "index_path": str(self.index_path),
            "meta_path": str(self.meta_path),
            "is_ready": self.is_ready(),
        }
