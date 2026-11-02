"""
Semantic and Baseline Retriever for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Implements:
1. Dense Semantic Retrieval via FAISS IndexFlatIP + all-MiniLM-L6-v2.
2. Baseline Sparse Keyword / TF-IDF matching for Mid-Term Review architecture comparison.
3. Automatic confidence thresholding to prevent hallucination.
"""

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from config import config
from rag.embeddings import EmbeddingEngine
from rag.vector_store import FAISSVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class Retriever:
    """Combines Dense Semantic FAISS retrieval with baseline keyword search."""

    def __init__(
        self,
        embedding_engine: Optional[EmbeddingEngine] = None,
        vector_store: Optional[FAISSVectorStore] = None,
    ):
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        self.vector_store = vector_store or FAISSVectorStore()

    def build_or_refresh_index(self, chunks_file: Optional[Path] = None) -> int:
        """
        Reads processed chunks from JSON, generates normalized embeddings,
        builds the FAISS index, and persists both index and metadata to disk.
        """
        file_path = Path(chunks_file or (config.DATA_PROCESSED_DIR / "chunks.json"))
        if not file_path.exists():
            raise FileNotFoundError(f"Chunks file not found at: {file_path}. Run ingestion pipeline first.")

        logger.info("Loading text chunks from: %s", file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        if not chunks:
            raise ValueError(f"No chunks found in {file_path}")

        logger.info("Building vector index for %d chunks...", len(chunks))
        embeddings = self.embedding_engine.embed_chunks(chunks)

        self.vector_store.build_from_chunks(chunks, embeddings)
        self.vector_store.save()
        logger.info("FAISS vector store successfully built and saved (%d vectors).", len(chunks))
        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        threshold: float = None,
    ) -> List[Dict[str, Any]]:
        """
        Performs dense semantic search for a user query.
        Retrieves top_k chunks and applies similarity confidence threshold cut-off.
        """
        top_k = top_k or config.TOP_K_RETRIEVAL
        threshold = threshold if threshold is not None else config.SIMILARITY_THRESHOLD

        if not self.vector_store.is_ready():
            logger.warning("Vector store is not ready. Attempting to build from processed chunks...")
            try:
                self.build_or_refresh_index()
            except Exception as err:
                logger.error("Could not build vector store: %s", err)
                return []

        # 1. Embed query
        query_vec = self.embedding_engine.embed_query(query)

        # 2. Search FAISS index
        raw_results = self.vector_store.search(query_vec, top_k=top_k)

        # 3. Filter by similarity threshold
        filtered_results = []
        for match in raw_results:
            score = match["score"]
            if score >= threshold:
                filtered_results.append(match)
            else:
                logger.debug("Filtered out chunk %s: score %.3f < threshold %.3f", match["chunk_id"], score, threshold)

        logger.info(
            "Query: '%s' -> Retrieved %d chunks (raw: %d, threshold: %.2f)",
            query,
            len(filtered_results),
            len(raw_results),
            threshold,
        )
        return filtered_results

    def baseline_keyword_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Baseline Sparse Term Matching (TF-IDF style term frequency).
        Required for CS 474 Mid-Term Review: 'initial results vs baseline'.
        """
        if not self.vector_store.metadata:
            return []

        # Tokenize query
        query_tokens = set(re.findall(r"\b\w{3,}\b", query.lower()))
        if not query_tokens:
            return []

        results = []
        for idx, chunk in enumerate(self.vector_store.metadata):
            text = chunk.get("text", "").lower()
            text_tokens = re.findall(r"\b\w{3,}\b", text)
            if not text_tokens:
                continue

            token_counts = Counter(text_tokens)
            doc_len = len(text_tokens)

            # Simple TF-based score with query term overlap
            score = 0.0
            matches_count = 0
            for qt in query_tokens:
                if qt in token_counts:
                    tf = token_counts[qt] / doc_len
                    score += tf
                    matches_count += 1

            if matches_count > 0:
                # Add overlap bonus
                overlap_ratio = matches_count / len(query_tokens)
                final_score = score * overlap_ratio * 10.0
                results.append({
                    "score": round(float(final_score), 4),
                    "chunk_id": chunk.get("chunk_id", f"chunk_{idx}"),
                    "text": chunk.get("text", ""),
                    "document_title": chunk.get("document_title", ""),
                    "source_url": chunk.get("source_url", ""),
                    "page_number": chunk.get("page_number", 1),
                    "metadata": chunk,
                })

        # Sort descending by score
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def compare_semantic_vs_baseline(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Produces a side-by-side comparison between Semantic Dense Retrieval (Proposed)
        and Keyword Search (Baseline) for presentation demonstration and evaluation.
        """
        semantic_matches = self.retrieve(query, top_k=top_k, threshold=0.10)
        baseline_matches = self.baseline_keyword_search(query, top_k=top_k)

        return {
            "query": query,
            "semantic_retrieval": [
                {
                    "title": m["document_title"],
                    "page": m["page_number"],
                    "score": round(m["score"], 4),
                    "snippet": m["text"][:160] + "...",
                }
                for m in semantic_matches
            ],
            "baseline_keyword_search": [
                {
                    "title": m["document_title"],
                    "page": m["page_number"],
                    "score": round(m["score"], 4),
                    "snippet": m["text"][:160] + "...",
                }
                for m in baseline_matches
            ],
        }
