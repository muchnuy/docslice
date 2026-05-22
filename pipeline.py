"""Pipeline — orchestrate Chunker → Embedder → Indexer → Retriever → Answerer."""
from __future__ import annotations
import logging
from pathlib import Path
from .core.llm import LLMClient
from .core.types import IndexedChunk, Answer
from .core.config import settings
from .core.index import save_index, load_index
from .agents.chunker import ChunkerAgent
from .agents.embedder import EmbedderAgent
from .agents.indexer import IndexerAgent
from .agents.retriever import RetrieverAgent
from .agents.answerer import AnswererAgent

log = logging.getLogger("docslice")


def build_index(folder: str | Path, *, index_dir: str | None = None) -> list[IndexedChunk]:
    """Run Chunker + Embedder, persist to disk, return indexed chunks."""
    chunker = ChunkerAgent()
    chunks = chunker.chunk_folder(folder)
    log.info(f"chunked {len(chunks)} chunks from {folder}")
    if not chunks:
        return []
    embedder = EmbedderAgent()
    indexed = embedder.embed_chunks(chunks)
    save_index(indexed, index_dir=index_dir)
    return indexed


async def ask(question: str, *, k: int | None = None, index_dir: str | None = None) -> Answer:
    """Load index from disk, retrieve, answer."""
    indexed = load_index(index_dir=index_dir)
    if not indexed:
        return Answer(
            question=question,
            text="",
            error="no index found — run `docslice index <folder>` first",
        )
    llm = LLMClient()
    try:
        embedder = EmbedderAgent()
        indexer = IndexerAgent(indexed)
        retriever = RetrieverAgent(llm, embedder, indexer)
        answerer = AnswererAgent(llm)

        hyde, retrieved = await retriever.retrieve(question, k=k)
        log.info(f"retrieved {len(retrieved)} chunks (hyde len={len(hyde)})")
        ans = await answerer.answer(question, retrieved)
        ans.hyde_query = hyde
        return ans
    finally:
        await llm.aclose()
