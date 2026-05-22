"""Core dataclasses: Chunk → IndexedChunk → RetrievedChunk → Answer."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Chunk:
    """Raw chunk produced by the chunker."""
    chunk_id: str
    doc_id: str  # source filename
    heading: str  # section heading lineage, e.g. "Background > LoRA"
    text: str
    char_start: int = 0
    char_end: int = 0
    token_estimate: int = 0


@dataclass
class IndexedChunk:
    """Chunk with embedding + BM25 tokens, ready to retrieve."""
    chunk: Chunk
    embedding: list[float] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    """Chunk surfaced by the retriever, with combined score."""
    chunk: Chunk
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str] = field(default_factory=list)  # chunk_ids referenced
    sources: list[RetrievedChunk] = field(default_factory=list)
    hyde_query: str = ""
    error: str = ""
