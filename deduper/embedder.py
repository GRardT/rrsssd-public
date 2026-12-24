"""
Embedding module for the deduper service.
Handles text embedding using sentence-transformers.
"""

import logging
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from config import get_settings

# Get settings
settings = get_settings()

# Setup logging
logger = logging.getLogger(__name__)


class Embedder:
    """
    Singleton wrapper for SentenceTransformer embedding model.
    Provides text embedding with normalization and truncation.
    """

    _instance: Optional["Embedder"] = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls) -> "Embedder":
        """Singleton pattern to ensure only one model instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize the embedder with the sentence transformer model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {settings.embedding_model}")
            try:
                self._model = SentenceTransformer(
                    settings.embedding_model,
                    cache_folder="/app/cache",
                )
                logger.info(f"Model loaded successfully. Dimensions: {settings.embedding_dimensions}")
            except Exception as e:
                logger.error(f"Failed to load embedding model: {e}")
                raise

    def embed(self, text: str) -> List[float]:
        """
        Generate embedding for text.

        Args:
            text: Input text to embed

        Returns:
            Normalized embedding vector as list of floats
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding, returning zero vector")
            return [0.0] * settings.embedding_dimensions

        try:
            max_chars = 512 * 4
            if len(text) > max_chars:
                text = text[:max_chars]
                logger.debug(f"Text truncated to {max_chars} characters")

            embedding = self._model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            if len(embedding) != settings.embedding_dimensions:
                logger.error(
                    f"Embedding dimension mismatch: expected {settings.embedding_dimensions}, got {len(embedding)}"
                )
                raise ValueError("Embedding dimension mismatch")

            return embedding.tolist()

        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts efficiently.

        Args:
            texts: List of input texts

        Returns:
            List of normalized embedding vectors
        """
        if not texts:
            return []

        valid_texts = []
        empty_indices = []

        for i, text in enumerate(texts):
            if text and text.strip():
                max_chars = 512 * 4
                if len(text) > max_chars:
                    text = text[:max_chars]
                valid_texts.append(text)
            else:
                empty_indices.append(i)

        if not valid_texts:
            return [[0.0] * settings.embedding_dimensions] * len(texts)

        try:
            embeddings = self._model.encode(
                valid_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=32,
            )

            result = []
            valid_idx = 0

            for i in range(len(texts)):
                if i in empty_indices:
                    result.append([0.0] * settings.embedding_dimensions)
                else:
                    result.append(embeddings[valid_idx].tolist())
                    valid_idx += 1

            return result

        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise

    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Compute cosine similarity between two normalized embeddings.
        For normalized vectors, cosine similarity = dot product.
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        similarity = np.dot(vec1, vec2)
        return float(np.clip(similarity, -1.0, 1.0))


_embedder: Optional[Embedder] = None


def get_embedder() -> Embedder:
    """
    Get or create the global embedder instance.
    """
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def embed_text(text: str) -> List[float]:
    """
    Convenience function to embed a single text.
    """
    return get_embedder().embed(text)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Convenience function to embed multiple texts.
    """
    return get_embedder().embed_batch(texts)
