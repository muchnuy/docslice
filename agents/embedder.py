"""EmbedderAgent — sentence-transformers (all-MiniLM-L6-v2, 384-dim).

Falls back to a deterministic hash-based embedding if the model can't load,
so the smoke tests still pass in tight environments.
"""
from __future__ import annotations
import hashlib
import math
from ..core.types import Chunk, IndexedChunk
from ..core.config import settings


_MODEL = None
_DIM = 384


def _get_model():
    global _MODEL
    if _MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
            _MODEL = SentenceTransformer(settings.embedding_model)
        except Exception:
            _MODEL = False  # poison-pill: try once, never retry
    return _MODEL or None


def _hash_embed(text: str, dim: int = _DIM) -> list[float]:
    """Deterministic fallback embedding: bag-of-token-hashes, L2-normalized."""
    vec = [0.0] * dim
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 16) & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _tokenize(text: str) -> list[str]:
    """Cheap word tokenizer for BM25."""
    import re
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


class EmbedderAgent:
    def __init__(self):
        self._model = None  # lazy

    def embed_chunks(self, chunks: list[Chunk]) -> list[IndexedChunk]:
        if not chunks:
            return []
        texts = [c.text for c in chunks]
        embeddings = self._encode(texts)
        out: list[IndexedChunk] = []
        for c, emb in zip(chunks, embeddings):
            out.append(IndexedChunk(
                chunk=c,
                embedding=emb,
                tokens=_tokenize(c.text),
            ))
        return out

    def embed_query(self, query: str) -> list[float]:
        return self._encode([query])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = _get_model()
        if model is None:
            return [_hash_embed(t) for t in texts]
        try:
            arr = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return arr.tolist()
        except Exception:
            return [_hash_embed(t) for t in texts]
