"""RetrieverAgent — HyDE expansion + hybrid retrieval + simple re-rank.

Pipeline:
  1. Ask LLM to write a hypothetical answer paragraph (HyDE).
  2. Embed (question + HyDE) and tokenize for BM25.
  3. Hybrid score via IndexerAgent (dense + sparse).
  4. Re-rank: bonus for heading-keyword overlap with the question.
"""
from __future__ import annotations
import re
from ..core.llm import LLMClient
from ..core.types import IndexedChunk, RetrievedChunk
from ..core.config import settings
from .embedder import EmbedderAgent, _tokenize
from .indexer import IndexerAgent


HYDE_SYSTEM = (
    "You are a HyDE expander for a retrieval system. Given a user question, "
    "write ONE concise paragraph (3-5 sentences) that would plausibly appear "
    "in a high-quality reference document answering the question. Use precise "
    "domain vocabulary. Do not hedge, do not say 'I don't know'."
)


class RetrieverAgent:
    def __init__(self, llm: LLMClient, embedder: EmbedderAgent, indexer: IndexerAgent):
        self.llm = llm
        self.embedder = embedder
        self.indexer = indexer

    async def retrieve(self, question: str, k: int | None = None) -> tuple[str, list[RetrievedChunk]]:
        k = k or settings.top_k
        # 1. HyDE
        try:
            hyde = await self.llm.chat(HYDE_SYSTEM, f"Question: {question}", max_tokens=300)
        except Exception:
            hyde = ""
        # 2. Embed (question + HyDE)
        composite = f"{question}\n\n{hyde}".strip()
        q_emb = self.embedder.embed_query(composite)
        q_tokens = _tokenize(f"{question} {hyde}")
        # 3. Hybrid
        # over-fetch then re-rank
        candidates = self.indexer.hybrid_topk(q_emb, q_tokens, k=max(k * 3, k), alpha=0.6)
        # 4. Re-rank with heading bonus
        q_terms = set(_tokenize(question))
        reranked: list[tuple[float, int, float, float]] = []
        for idx, combined, dense, sparse in candidates:
            ic = self.indexer.indexed[idx]
            heading_terms = set(_tokenize(ic.chunk.heading))
            overlap = len(q_terms & heading_terms)
            bonus = 0.05 * overlap
            reranked.append((combined + bonus, idx, dense, sparse))
        reranked.sort(reverse=True)
        out: list[RetrievedChunk] = []
        for score, idx, dense, sparse in reranked[:k]:
            ic = self.indexer.indexed[idx]
            out.append(RetrievedChunk(
                chunk=ic.chunk,
                score=float(score),
                dense_score=float(dense),
                sparse_score=float(sparse),
            ))
        return hyde, out
