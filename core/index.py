"""Index persistence — save/load IndexedChunk list to disk."""
from __future__ import annotations
import json
from pathlib import Path
from .types import Chunk, IndexedChunk
from .config import settings


def _index_path(index_dir: str | None = None) -> Path:
    base = Path(index_dir or settings.index_dir)
    return base


def save_index(chunks: list[IndexedChunk], index_dir: str | None = None) -> Path:
    base = _index_path(index_dir)
    base.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "embedding_dim": len(chunks[0].embedding) if chunks and chunks[0].embedding else 0,
        "chunks": [
            {
                "chunk_id": ic.chunk.chunk_id,
                "doc_id": ic.chunk.doc_id,
                "heading": ic.chunk.heading,
                "text": ic.chunk.text,
                "char_start": ic.chunk.char_start,
                "char_end": ic.chunk.char_end,
                "token_estimate": ic.chunk.token_estimate,
                "embedding": ic.embedding,
                "tokens": ic.tokens,
            }
            for ic in chunks
        ],
    }
    out = base / "index.json"
    out.write_text(json.dumps(data, default=str))
    return out


def load_index(index_dir: str | None = None) -> list[IndexedChunk] | None:
    base = _index_path(index_dir)
    p = base / "index.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    out: list[IndexedChunk] = []
    for c in data.get("chunks", []):
        chunk = Chunk(
            chunk_id=c["chunk_id"],
            doc_id=c["doc_id"],
            heading=c.get("heading", ""),
            text=c.get("text", ""),
            char_start=c.get("char_start", 0),
            char_end=c.get("char_end", 0),
            token_estimate=c.get("token_estimate", 0),
        )
        out.append(IndexedChunk(
            chunk=chunk,
            embedding=c.get("embedding", []),
            tokens=c.get("tokens", []),
        ))
    return out
