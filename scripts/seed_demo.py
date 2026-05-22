"""Write 5 sample markdown docs covering ML topics — used for the zero-config demo.

Usage:
    python -m docslice.scripts.seed_demo --out ./demo_docs
"""
from __future__ import annotations
import argparse
from pathlib import Path


DOCS: dict[str, str] = {
    "lora.md": """# LoRA — Low-Rank Adaptation

## Background

LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning method introduced by Hu et al. in 2021.
Instead of updating every weight in a pretrained transformer, LoRA freezes the original weights and
injects a pair of small trainable matrices A and B into selected layers, typically the attention
projection matrices. The effective weight update is the low-rank product B @ A, where the rank r is
much smaller than the full hidden dimension.

## Why it works

Empirical evidence suggests fine-tuning updates have low intrinsic rank, meaning a tiny subspace of
parameter changes captures most of the task adaptation. By forcing the update through a rank-r
bottleneck, LoRA matches full fine-tuning quality on many downstream tasks while training only
0.1 to 1 percent of the original parameters.

## Practical benefits

The frozen base model can be shared across many task-specific adapters, each only a few megabytes.
Switching tasks means swapping adapters without reloading the base weights. Training memory drops
because optimizer states and gradients only exist for the small adapter matrices, which is the
foundation that QLoRA later builds on.
""",
    "qlora.md": """# QLoRA — Quantized LoRA

## What QLoRA adds on top of LoRA

QLoRA, proposed by Dettmers et al. in 2023, combines 4-bit quantization of the frozen base model
with LoRA adapters trained in higher precision. The key contribution is showing that you can
fine-tune a 65B parameter model on a single 48GB GPU without losing quality compared to 16-bit
fine-tuning.

## Three core innovations

QLoRA introduces NF4, a 4-bit NormalFloat data type that is information-theoretically optimal for
weights drawn from a normal distribution. Double quantization further compresses the quantization
constants themselves, saving roughly 0.37 bits per parameter on average. Paged optimizers use
NVIDIA unified memory to handle gradient checkpointing spikes without out-of-memory crashes.

## Difference from plain LoRA

Plain LoRA keeps the frozen base weights in 16-bit precision, so memory is dominated by the base
model itself. QLoRA quantizes those frozen weights to 4-bit NF4, dramatically cutting memory while
keeping the trainable LoRA adapters in 16-bit BFloat16. Gradients flow through the dequantized
weights, but only the small adapter matrices receive optimizer updates. Net effect: a 4x memory
reduction over LoRA at near-equivalent task quality.
""",
    "rag.md": """# Retrieval Augmented Generation

## Definition

Retrieval Augmented Generation, or RAG, is an architecture that grounds a language model's
output in an external knowledge store retrieved at inference time. A user query is first embedded
and used to fetch relevant document chunks from a vector index, then those chunks are concatenated
into the prompt as context.

## Why it beats pure parametric memory

Large language models hallucinate when asked about facts outside their training distribution or
that have changed since training. RAG sidesteps this by treating the model as a reasoning engine
over fresh, citable evidence. Updating the knowledge store does not require retraining, and answers
can include source attribution which is critical for audit-ready use cases like legal, medical,
and financial assistants.

## Common pipeline

A typical RAG pipeline performs document ingestion (chunking, embedding, indexing), then retrieval
(dense vector search, often hybridized with BM25), then optional re-ranking with a cross-encoder,
and finally generation conditioned on the top-k chunks. Citation handling is usually implemented
by tagging each chunk with a stable id and asking the generator to cite ids inline.
""",
    "attention.md": """# Attention Mechanism

## Scaled dot-product attention

The attention mechanism, introduced in 'Attention Is All You Need' (Vaswani et al., 2017), computes
a weighted sum of value vectors where the weights come from comparing a query vector against a set
of key vectors. The standard form is softmax(Q K^T / sqrt(d_k)) V, where the sqrt(d_k) factor
prevents the softmax from saturating when key dimensions grow large.

## Multi-head attention

Instead of one attention computation, transformers run several attention heads in parallel, each
with its own learned projections of Q, K, and V. The outputs are concatenated and projected back
to the model dimension. Different heads tend to specialize, with some tracking syntactic relations
and others tracking long-range semantic dependencies.

## Self-attention vs cross-attention

In self-attention, queries, keys, and values all come from the same sequence, letting each token
attend to every other token. In cross-attention, the queries come from one sequence (the decoder)
while keys and values come from another (the encoder), which is how encoder-decoder models pass
information from input to output.
""",
    "transformers.md": """# Transformer Architecture

## Block layout

A transformer block stacks two sublayers: a multi-head self-attention sublayer and a position-wise
feedforward network. Each sublayer is wrapped with residual connections and layer normalization,
which together stabilize gradients in deep stacks of dozens of blocks. The original paper used
post-LN ordering, but most modern implementations switched to pre-LN for better training stability.

## Positional encoding

Because attention is permutation invariant, transformers need an explicit signal of token position.
The original paper used fixed sinusoidal positional encodings added to token embeddings. Modern
variants commonly use learned absolute positions, rotary position embeddings (RoPE), or ALiBi
biases injected directly into attention scores, each with different extrapolation behavior at
inference time.

## Encoder, decoder, and decoder-only

The original transformer was an encoder-decoder for translation. BERT-style models keep only the
encoder for understanding tasks. GPT-style models keep only the decoder, mask future tokens so
each position can only attend to previous positions, and produce text autoregressively. The
decoder-only variant has become the dominant design for general-purpose language models because
of its training simplicity and scaling properties.
""",
}


def seed(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, body in DOCS.items():
        p = out / name
        p.write_text(body)
        written.append(p)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./demo_docs")
    args = ap.parse_args()
    paths = seed(args.out)
    print(f"udah ditulis {len(paths)} dokumen ke {args.out}:")
    for p in paths:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
