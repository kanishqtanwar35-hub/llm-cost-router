"""Embedder for the semantic cache — local, CPU, free.

Deliberately small: the cache's whole value proposition is that a lookup costs
far less than a model call, so a heavyweight embedder would undo the saving it
exists to produce.
"""

from functools import lru_cache
from typing import List

import numpy as np

from src.router.logger import logger


class LocalEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        logger.info("loading cache embedder %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def encode_one(self, text: str) -> np.ndarray:
        # Normalised at encode time so the cache's similarity search is a plain
        # dot product rather than a division per comparison.
        return self.model.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True,
        )[0].astype(np.float32)

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True,
        ).astype(np.float32)


class HashEmbedder:
    """Dependency-free fallback: hashed bag-of-words.

    Far weaker than a real embedder — it matches vocabulary overlap, not
    meaning — so paraphrases with no shared words will miss. It exists so the
    cache is exercisable in environments without sentence-transformers, and the
    report says which embedder produced the hit rate.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.model_name = f"hash-{dim}"

    def encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            vec[hash(token) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self.encode_one(t) for t in texts])


@lru_cache(maxsize=1)
def get_embedder():
    try:
        return LocalEmbedder()
    except Exception as e:
        logger.warning("sentence-transformers unavailable (%s) — using HashEmbedder", e)
        return HashEmbedder()
