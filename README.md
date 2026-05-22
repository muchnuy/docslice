# DocSlice — RAG-as-a-Service Multi-Agent

Drop a folder of PDFs / Markdown, dapet API yang bisa ditanya. 60 detik dari folder ke jawaban dengan sitasi. Multi-agent: **ChunkerAgent**, **EmbedderAgent**, **IndexerAgent**, **RetrieverAgent**, **AnswererAgent**.

## Why

Bikin RAG dari nol itu repetitif: chunking yang oke, hybrid retrieval, HyDE, sitasi inline. DocSlice ngebungkus best-practice itu jadi satu CLI/API. Lo tinggal arahin ke folder dokumen, langsung dapet `/ask` endpoint yang ngembaliin jawaban + chunk yang dirujuk.

## Flow

```
folder of .md / .pdf / .txt
        │
        ▼
  ChunkerAgent     (heading-aware + paragraph packing, ~500 tokens)
        │
        ▼
  EmbedderAgent    (sentence-transformers all-MiniLM-L6-v2, 384-dim)
        │
        ▼
  IndexerAgent     (numpy cosine + BM25 hybrid, persisted to .docslice_index/)
        │
        ▼
  RetrieverAgent   (HyDE expansion → hybrid top-k → heading bonus re-rank)
        │
        ▼
  AnswererAgent    (grounded answer with [chunk_id] citations inline)
        │
        ▼
   Answer + citations + source spans
```

## Stack

- Python 3.12 + FastAPI + Typer
- sentence-transformers (all-MiniLM-L6-v2, 384-dim)
- rank-bm25 for sparse scoring
- pypdf for PDF extraction
- LLM: MiMo / OpenAI-compatible, with deterministic MockLLM fallback
- Tests: pytest

## Quickstart (zero-config demo)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Write 5 sample markdown docs covering LoRA, QLoRA, RAG, attention, transformers
python -m docslice.scripts.seed_demo --out ./demo_docs

# 2. Index them (run from /workspace, parent of docslice/)
python -m docslice index ./demo_docs

# 3. Ask a question
python -m docslice ask "What is QLoRA and how does it differ from LoRA?"

# 4. Or run as a server
python -m docslice serve --port 8091
curl -X POST localhost:8091/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How does HyDE help retrieval?"}'
```

**No API key?** The pipeline auto-falls back to a deterministic `MockLLM` that
- routes by the first line of the system prompt,
- generates a HyDE expansion seeded by the question's keywords,
- composes an answer by stitching the top-2 retrieved chunks together with `[chunk_id]` citations.

End-to-end demo runs zero-config. Drop in `LLM_API_KEY` to swap to a real LLM.

## How it works

**ChunkerAgent** splits markdown by `#/##/###` headings, tracks lineage (`Background > LoRA`), then packs paragraphs greedily up to ~500 tokens. PDFs are routed through `pypdf` first, then chunked the same way. Each chunk gets a stable id `<filename>::<n>` used as the citation handle.

**EmbedderAgent** encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` (384-dim, normalized). If the model can't load (offline, missing dep), it falls back to a deterministic md5-hash bag-of-tokens embedding so the rest of the pipeline still demonstrates real retrieval.

**IndexerAgent** keeps two parallel indexes: a numpy matrix for cosine similarity and a `BM25Okapi` for lexical scoring. `hybrid_topk` min-max normalizes both and fuses with `alpha=0.6` (dense-leaning).

**RetrieverAgent** does HyDE: it asks the LLM for a hypothetical answer paragraph, embeds `question + hypothesis`, runs hybrid retrieval, then re-ranks with a small bonus when chunk headings overlap with question terms.

**AnswererAgent** packages retrieved chunks as `[chunk_id] heading\ntext` blocks, asks the LLM to answer with inline `[chunk_id]` citations, then validates that every citation matches a real source.

## Layout

```
docslice/
├── agents/
│   ├── chunker.py
│   ├── embedder.py
│   ├── indexer.py
│   ├── retriever.py
│   └── answerer.py
├── core/
│   ├── llm.py        # OpenAI-compatible + MockLLM
│   ├── config.py
│   ├── index.py      # save/load .docslice_index/
│   └── types.py
├── scripts/
│   └── seed_demo.py  # 5 sample docs
├── pipeline.py       # orchestrate all 5 agents
├── server.py         # FastAPI: /health /index /ask
├── cli.py            # typer: index / ask / serve
└── tests/
```

## Config

`.env`:
```
LLM_PROVIDER=mimo
LLM_API_KEY=
LLM_BASE_URL=https://api.xiaomimimo.com/v1
LLM_MODEL=mimo-large

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
INDEX_DIR=.docslice_index
CHUNK_TOKENS=500
CHUNK_OVERLAP=80
TOP_K=5
```

## License

MIT
