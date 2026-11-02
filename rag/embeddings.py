"""
Embeddings Engine for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Uses SentenceTransformers (all-MiniLM-L6-v2) to generate normalized 384-dimensional dense vectors.
Supports both online downloading and offline/cached loading.
"""

import logging
import os
from typing import List, Union
import numpy as np
from config import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """Generates L2-normalized dense vector embeddings for text chunks and queries."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.dimension = 384  # all-MiniLM-L6-v2 output dimension
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        """Loads the SentenceTransformer model with local cache priority."""
        from sentence_transformers import SentenceTransformer

        logger.info("Initializing SentenceTransformer model: %s...", self.model_name)

        # 1. Attempt local cache loading first (avoids unnecessary HF network requests)
        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
            logger.info("Loaded '%s' from local Hugging Face cache (dim: %d).", self.model_name, self.dimension)
            return
        except Exception as local_err:
            logger.debug("Local cache load skipped: %s. Attempting standard load...", local_err)

        # 2. Standard load (downloads if online)
        try:
            self._model = SentenceTransformer(self.model_name)
            logger.info("SentenceTransformer model loaded successfully (dim: %d).", self.dimension)
        except Exception as err:
            logger.error("Failed to load SentenceTransformer model %s: %s", self.model_name, err)
            raise RuntimeError(
                f"Could not initialize embedding model '{self.model_name}'. "
                f"Details: {err}"
            ) from err

    @property
    def model(self):
        if self._model is None:
            self._load_model()
        return self._model

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generates an L2-normalized 1D float32 embedding vector for a single text string.
        Shape: (384,)
        """
        if not text or not text.strip():
            return np.zeros((self.dimension,), dtype=np.float32)

        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2 normalization for Cosine Similarity
            show_progress_bar=False,
        )
        return vector.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embeds a user query and returns a 2D float32 array suitable for FAISS search.
        Shape: (1, 384)
        """
        vector_1d = self.embed_text(query)
        return np.expand_dims(vector_1d, axis=0)

    def embed_chunks(self, chunks: List[Union[str, dict]], batch_size: int = 32) -> np.ndarray:
        """
        Generates normalized embeddings for a batch of chunks.
        Accepts list of raw strings or list of chunk dicts containing 'text'.
        Returns 2D float32 array of shape (N, 384).
        """
        if not chunks:
            return np.empty((0, self.dimension), dtype=np.float32)

        texts = []
        for c in chunks:
            if isinstance(c, dict):
                texts.append(c.get("text", ""))
            else:
                texts.append(str(c))

        logger.info("Generating embeddings for %d text chunks (batch_size=%d)...", len(texts), batch_size)
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # Critical for Cosine Similarity via Inner Product
            show_progress_bar=len(texts) > 20,
        )
        return embeddings.astype(np.float32)
