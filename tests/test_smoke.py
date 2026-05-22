"""Smoke tests covering each agent + the pipeline end-to-end.

These tests rely only on the deterministic MockLLM + the hash-based embedding
fallback, so they run with zero external dependencies.
"""
from __future__ import annotations
import asyncio
from pathlib import Path
import pytest

from docslice.agents.chunker import ChunkerAgent
from docslice.agents.embedder import EmbedderAgent
from docslice.agents.indexer import IndexerAgent
from docslice.agents.retriever import RetrieverAgent
from docslice.agents.answerer import AnswererAgent
from docslice.core.llm import LLMClient
from docslice.core.index import save_index, load_index
from docslice.scripts.seed_demo import seed


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    p = tmp_path_factory.mktemp("docs")
    seed(p)
    return p


@pytest.fixture(scope="module")
def chunks(demo_dir):
    return ChunkerAgent(target_tokens=200).chunk_folder(demo_dir)


# ── ChunkerAgent ───────────────────────────────────────────────────────────────

def test_chunker_splits_by_heading(chunks):
    # there should be more chunks than documents because each doc has headings
    assert len(chunks) >= 5
    docs = {c.doc_id for c in chunks}
    assert {"lora.md", "qlora.md", "rag.md", "attention.md", "transformers.md"} <= docs


def test_chunker_preserves_heading_lineage(chunks):
    # every chunk after the first heading should carry a non-empty heading lineage
    qlora_chunks = [c for c in chunks if c.doc_id == "qlora.md"]
    assert qlora_chunks, "qlora chunks missing"
    assert any("QLoRA" in c.heading for c in qlora_chunks)


def test_chunker_chunk_ids_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


# ── EmbedderAgent ──────────────────────────────────────────────────────────────

def test_embedder_shape(chunks):
    embedder = EmbedderAgent()
    indexed = embedder.embed_chunks(chunks[:3])
    assert len(indexed) == 3
    dim = len(indexed[0].embedding)
    assert dim > 0
    # all embeddings same dimension
    assert all(len(ic.embedding) == dim for ic in indexed)
    # all chunks tokenized for BM25
    assert all(len(ic.tokens) > 0 for ic in indexed)


# ── IndexerAgent ───────────────────────────────────────────────────────────────

def test_indexer_topk_returns_results(chunks):
    embedder = EmbedderAgent()
    indexed = embedder.embed_chunks(chunks)
    indexer = IndexerAgent(indexed)
    q_emb = embedder.embed_query("What is QLoRA?")
    from docslice.agents.embedder import _tokenize
    out = indexer.hybrid_topk(q_emb, _tokenize("What is QLoRA?"), k=3)
    assert len(out) == 3
    # each entry: (idx, combined, dense, sparse)
    for idx, combined, dense, sparse in out:
        assert 0 <= idx < len(indexed)


def test_index_roundtrip(chunks, tmp_path):
    embedder = EmbedderAgent()
    indexed = embedder.embed_chunks(chunks[:4])
    save_index(indexed, index_dir=str(tmp_path / "idx"))
    loaded = load_index(index_dir=str(tmp_path / "idx"))
    assert loaded is not None
    assert len(loaded) == len(indexed)
    assert loaded[0].chunk.chunk_id == indexed[0].chunk.chunk_id
    assert loaded[0].embedding == indexed[0].embedding


# ── RetrieverAgent ─────────────────────────────────────────────────────────────

def test_retriever_returns_topk(chunks):
    async def _run():
        embedder = EmbedderAgent()
        indexed = embedder.embed_chunks(chunks)
        indexer = IndexerAgent(indexed)
        llm = LLMClient()
        try:
            retriever = RetrieverAgent(llm, embedder, indexer)
            hyde, results = await retriever.retrieve("What is QLoRA and how does it differ from LoRA?", k=3)
        finally:
            await llm.aclose()
        return hyde, results

    hyde, results = asyncio.run(_run())
    assert len(results) == 3
    # HyDE must produce something via MockLLM
    assert hyde and len(hyde) > 20
    # qlora.md should be in the top results for a QLoRA question
    doc_ids = {r.chunk.doc_id for r in results}
    assert "qlora.md" in doc_ids


# ── AnswererAgent ──────────────────────────────────────────────────────────────

def test_answerer_includes_citations(chunks):
    async def _run():
        embedder = EmbedderAgent()
        indexed = embedder.embed_chunks(chunks)
        indexer = IndexerAgent(indexed)
        llm = LLMClient()
        try:
            retriever = RetrieverAgent(llm, embedder, indexer)
            answerer = AnswererAgent(llm)
            _, retrieved = await retriever.retrieve("What is QLoRA?", k=3)
            ans = await answerer.answer("What is QLoRA?", retrieved)
        finally:
            await llm.aclose()
        return ans

    ans = asyncio.run(_run())
    assert ans.text
    assert ans.citations, f"no citations extracted from: {ans.text!r}"
    # every citation should map to a real source chunk_id
    source_ids = {rc.chunk.chunk_id for rc in ans.sources}
    for c in ans.citations:
        assert c in source_ids


# ── Pipeline end-to-end ────────────────────────────────────────────────────────

def test_pipeline_end_to_end(demo_dir, tmp_path):
    from docslice.pipeline import build_index, ask
    idx_dir = str(tmp_path / "pipeline_idx")
    indexed = build_index(demo_dir, index_dir=idx_dir)
    assert indexed
    ans = asyncio.run(ask("What is QLoRA and how does it differ from LoRA?", k=4, index_dir=idx_dir))
    assert ans.text
    assert ans.error == ""
    assert ans.sources
