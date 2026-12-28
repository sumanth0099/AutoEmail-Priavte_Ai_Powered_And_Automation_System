"""Operation F: Semantic Vector Embeddings via Sentence Transformers (all-MiniLM-L6-v2).

Also provides modular helpers (`embed_query`, `cosine_similarity`, `parse_embedding_text`)
so semantic search over TEXT-stored embeddings can be added cleanly later.
"""

import json
import logging
from typing import List, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_DIMENSION = 384


class EmbeddingService:
    """Generates 384-dimensional embeddings using all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True once the SentenceTransformer model is loaded."""
        return self._model is not None

    def load(self) -> None:
        """Load the SentenceTransformer model once at application startup."""
        if self._model is not None:
            return
        logger.info("Loading Sentence Transformer model '%s'...", self.model_name)
        self._model = SentenceTransformer(self.model_name)
        logger.info("Loaded Sentence Transformer model '%s'.", self.model_name)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate one 384-dimensional embedding per combined email text."""
        if not texts:
            return []
        if self._model is None:
            raise RuntimeError("EmbeddingService model is not loaded.")

        normalized_texts = [text if text.strip() else " " for text in texts]
        vectors = self._model.encode(
            normalized_texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected ({len(texts)}, {EMBEDDING_DIMENSION}) embeddings, got {vectors.shape}."
            )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, query: str) -> List[float]:
        """Generate a 384-dimensional embedding for a user search query."""
        return self.embed_batch([query])[0]

    @staticmethod
    def parse_embedding_text(raw_embedding: str) -> List[float]:
        """Parse a TEXT-stored JSON embedding string from PostgreSQL into floats."""
        parsed = json.loads(raw_embedding)
        if not isinstance(parsed, list) or len(parsed) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Stored embedding must be a JSON array of length {EMBEDDING_DIMENSION}."
            )
        return [float(x) for x in parsed]

    @staticmethod
    def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        """Compute cosine similarity between two equal-length embedding vectors."""
        a = np.asarray(vec_a, dtype=np.float32)
        b = np.asarray(vec_b, dtype=np.float32)
        if a.shape != b.shape or a.ndim != 1:
            raise ValueError("Vectors must be 1-D arrays of identical length.")
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        return float(np.dot(a, b) / denom)
