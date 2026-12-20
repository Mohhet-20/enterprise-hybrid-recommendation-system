"""Semantic search over movie descriptions with a sentence-transformer.

Embeddings are L2-normalised so search is a single matrix-vector product, and they are cached on disk keyed by the
model name and a hash of the input texts, so a restart does not re-encode the catalog.
"""

from __future__ import annotations

import hashlib
import os
from typing import List, Sequence, Tuple

import numpy as np

from src.config import ROOT_DIR
from src.logging_config import logger

CACHE_DIR = os.path.join(ROOT_DIR, "data", "cache")


class EmbeddingIndex:
    def __init__(self, model_name: str, item_ids: Sequence[int], texts: Sequence[str], encoder=None) -> None:
        if len(item_ids) != len(texts):
            raise ValueError("item_ids and texts must have the same length")
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(model_name)
        self.encoder = encoder
        self.item_ids = np.asarray(item_ids, dtype=np.int64)
        digest = hashlib.sha256(("\n".join(texts) + "|" + model_name).encode("utf-8")).hexdigest()[:16]
        cache = os.path.join(CACHE_DIR, f"embeddings-{model_name.replace('/', '_')}-{digest}.npy")
        if os.path.exists(cache):
            self.vectors = np.load(cache)
        else:
            logger.info("Encoding %d item descriptions with %s", len(texts), model_name)
            self.vectors = self._encode(list(texts))
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.save(cache, self.vectors)

    def _encode(self, texts: List[str]) -> np.ndarray:
        vectors = np.asarray(self.encoder.encode(texts, convert_to_numpy=True, batch_size=128), dtype=np.float32)
        return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        query = query.strip()
        if not query:
            return []
        q = self._encode([query])[0]
        scores = self.vectors @ q
        k = min(top_k, len(scores))
        best = np.argpartition(-scores, k - 1)[:k]
        best = best[np.argsort(-scores[best], kind="stable")]
        return [(int(self.item_ids[i]), float(scores[i])) for i in best]
