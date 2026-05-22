"""LLM client — OpenAI-compatible chat with deterministic Mock fallback
when LLM_API_KEY is empty (so the demo runs without any provider)."""
from __future__ import annotations
import re
import httpx
from .config import settings


class LLMClient:
    """Façade. Routes to RealLLM if api_key set, else MockLLM."""

    def __init__(self):
        if settings.llm_api_key.strip():
            self._impl = _RealLLM()
        else:
            self._impl = _MockLLM()

    async def chat(self, system: str, user: str, *, max_tokens: int = 1000, temperature: float = 0.1) -> str:
        return await self._impl.chat(system, user, max_tokens=max_tokens, temperature=temperature)

    async def aclose(self):
        await self._impl.aclose()


class _RealLLM:
    def __init__(self):
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model
        self._client = httpx.AsyncClient(timeout=60.0)

    async def chat(self, system: str, user: str, *, max_tokens: int = 1000, temperature: float = 0.1) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        r = await self._client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    async def aclose(self):
        await self._client.aclose()


class _MockLLM:
    """Deterministic stub. Routes by FIRST line of system prompt to choose
    behaviour. Produces realistic outputs so the demo shows real RAG:
    HyDE expansion, then citation-bearing answers extracted from chunks
    handed in via the user prompt.
    """

    async def chat(self, system: str, user: str, *, max_tokens: int = 1000, temperature: float = 0.1) -> str:
        first = system.strip().splitlines()[0].lower() if system.strip() else ""
        if "hyde" in first or "hypothetical" in first:
            return self._hyde(user)
        if "answerer" in first or "answer the user" in first:
            return self._answer(user)
        return ""

    async def aclose(self):
        return

    # --- agent stubs ---

    @staticmethod
    def _extract_question(user: str) -> str:
        m = re.search(r"Question:\s*(.+)", user)
        return m.group(1).strip().split("\n")[0] if m else user.strip().split("\n")[0]

    def _hyde(self, user: str) -> str:
        """Produce a single hypothetical paragraph that mirrors the question
        with extra technical vocabulary so dense retrieval matches better.
        """
        q = self._extract_question(user)
        ql = q.lower()
        keywords: list[str] = []
        synonyms = {
            "lora": ["low-rank adaptation", "adapter", "rank decomposition", "fine-tuning"],
            "qlora": ["quantized low-rank adaptation", "4-bit quantization", "NF4", "double quantization", "paged optimizer"],
            "rag": ["retrieval augmented generation", "vector store", "context retrieval", "grounding"],
            "attention": ["self-attention", "query key value", "softmax", "scaled dot product"],
            "transformer": ["encoder decoder", "multi-head attention", "feedforward", "positional encoding"],
            "embedding": ["dense vector", "semantic representation", "cosine similarity"],
            "fine-tun": ["parameter-efficient fine-tuning", "PEFT", "training", "gradient update"],
            "quantiz": ["int8", "int4", "NF4", "memory efficient"],
        }
        for k, syns in synonyms.items():
            if k in ql:
                keywords.extend(syns)
        kw_blurb = ", ".join(keywords[:8]) if keywords else "machine learning, neural networks, training, inference"
        return (
            f"In modern machine learning literature, {q.rstrip('?.')} "
            f"is typically discussed alongside concepts such as {kw_blurb}. "
            f"The technique reduces compute or memory while preserving "
            f"downstream task performance, and is commonly compared with "
            f"full fine-tuning baselines on standard benchmarks."
        )

    def _answer(self, user: str) -> str:
        """Build an answer from the chunks listed in the user prompt.

        Expects the user prompt to contain a 'Sources:' section with blocks
        formatted as:
            [chunk_id] heading
            text...
        Strategy: pick top-2 chunks (assumed listed in score order),
        synthesize 2-3 sentences, append [chunk_id] citations inline.
        """
        question = self._extract_question(user)
        chunks = self._parse_chunks(user)
        if not chunks:
            return f"I don't have enough source material to answer: {question}"

        # take top 2 chunks (already ranked) and produce one citation each
        top = chunks[:2]
        sentences: list[str] = []
        for cid, heading, text in top:
            snippet = self._first_informative_sentence(text)
            if snippet:
                sentences.append(f"{snippet} [{cid}]")

        if not sentences:
            # fallback: just cite the first chunk verbatim
            cid, heading, text = top[0]
            sentences.append(f"{text[:240].strip()} [{cid}]")

        # if question asks for a comparison ("differ", "vs", "compare") and we
        # have 2 chunks, stitch them with a contrast clause for realism
        ql = question.lower()
        if any(k in ql for k in ("differ", " vs ", "compare", "difference")) and len(sentences) >= 2:
            return f"{sentences[0]} In contrast, {sentences[1]}"
        return " ".join(sentences)

    @staticmethod
    def _parse_chunks(user: str) -> list[tuple[str, str, str]]:
        """Return list of (chunk_id, heading, text) parsed from the Sources block."""
        m = re.search(r"Sources:\s*\n(.+)", user, re.DOTALL)
        if not m:
            return []
        body = m.group(1)
        # split on lines starting with "[chunk_id]"
        out: list[tuple[str, str, str]] = []
        current_id: str | None = None
        current_heading: str = ""
        current_text: list[str] = []
        for line in body.splitlines():
            head = re.match(r"\[([^\]]+)\]\s*(.*)", line)
            if head:
                if current_id is not None:
                    out.append((current_id, current_heading, "\n".join(current_text).strip()))
                current_id = head.group(1)
                current_heading = head.group(2).strip()
                current_text = []
            else:
                current_text.append(line)
        if current_id is not None:
            out.append((current_id, current_heading, "\n".join(current_text).strip()))
        return out

    @staticmethod
    def _first_informative_sentence(text: str) -> str:
        """Return the first sentence that's at least 30 chars long."""
        # split on sentence terminators
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        for p in parts:
            p = p.strip()
            if len(p) >= 30:
                return p
        return text.strip()[:240]
