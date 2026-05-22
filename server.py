"""FastAPI server."""
from __future__ import annotations
import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .core.config import settings
from .pipeline import build_index, ask

logging.basicConfig(level=settings.log_level)

app = FastAPI(title="DocSlice", version="0.1.0")


class IndexReq(BaseModel):
    folder: str
    index_dir: str | None = None


class AskReq(BaseModel):
    question: str
    k: int = 5
    index_dir: str | None = None


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/index")
async def build(req: IndexReq):
    p = Path(req.folder)
    if not p.exists() or not p.is_dir():
        raise HTTPException(400, f"folder not found: {req.folder}")
    try:
        indexed = build_index(p, index_dir=req.index_dir)
    except Exception as e:
        raise HTTPException(500, str(e))
    return {
        "ok": True,
        "chunks": len(indexed),
        "documents": sorted({ic.chunk.doc_id for ic in indexed}),
    }


@app.post("/ask")
async def ask_q(req: AskReq):
    try:
        ans = await ask(req.question, k=req.k, index_dir=req.index_dir)
    except Exception as e:
        raise HTTPException(500, str(e))
    return {
        "question": ans.question,
        "answer": ans.text,
        "citations": ans.citations,
        "hyde": ans.hyde_query,
        "sources": [
            {
                "chunk_id": rc.chunk.chunk_id,
                "doc_id": rc.chunk.doc_id,
                "heading": rc.chunk.heading,
                "score": rc.score,
                "dense": rc.dense_score,
                "sparse": rc.sparse_score,
                "preview": rc.chunk.text[:200],
            }
            for rc in ans.sources
        ],
        "error": ans.error,
    }
