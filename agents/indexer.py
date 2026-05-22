"""IndexerAgent — hybrid index (numpy cosine + BM25).

We keep the numpy index simple (no FAISS dependency). For the demo corpora
(<10k chunks), cosine via numpy.dot is plenty fast.
"""
from __future__ import annotations
import numpy as np
from rank_bm25 import BM25Okapi
from ..core.types import IndexedChunk


class IndexerAgent:
    def __init__(self, indexed: list[IndexedChunk]):
        self.indexed = indexed
        if indexed and indexed[0].embedding:
            self._matrix = np.array([ic.embedding for ic in indexed], dtype=np.float32)
        else:
            self._matrix = np.zeros((0, 0), dtype=np.float32)
        token_corpus = [ic.tokens or [""] for ic in indexed]
        self._bm25 = BM25Okapi(token_corpus) if token_corpus else None

    def __len__(self) -> int:
        return len(self.indexed)

    def dense_scores(self, query_embedding: list[float]) -> np.ndarray:
        if self._matrix.size == 0:
            return np.zeros(len(self.indexed), dtype=np.float32)
        q = np.array(query_embedding, dtype=np.float32)
        # embeddings are normalized → cosine == dot
        return self._matrix @ q

    def sparse_scores(self, query_tokens: list[str]) -> np.ndarray:
        if self._bm25 is None or not query_tokens:
            return np.zeros(len(self.indexed), dtype=np.float32)
        return np.array(self._bm25.get_scores(query_tokens), dtype=np.float32)

    def hybrid_topk(
        self,
        query_embedding: list[float],
        query_tokens: list[str],
        k: int = 5,
        alpha: float = 0.6,
    ) -> list[tuple[int, float, float, float]]:
        """Return top-k (idx, combined, dense, sparse) tuples."""
        if not self.indexed:
            return []
        dense = self.dense_scores(query_embedding)
        sparse = self.sparse_scores(query_tokens)
        # min-max normalize each for fair fusion
        d_norm = _minmax(dense)
        s_norm = _minmax(sparse)
        combined = alpha * d_norm + (1 - alpha) * s_norm
        order = np.argsort(-combined)[:k]
        return [(int(i), float(combined[i]), float(dense[i]), float(sparse[i])) for i in order]


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)
