"""AnswererAgent — generate answer with inline [chunk_id] citations."""
from __future__ import annotations
import re
from ..core.llm import LLMClient
from ..core.types import RetrievedChunk, Answer


ANSWERER_SYSTEM = (
    "You are an answerer that grounds every claim in the provided sources. "
    "Rules:\n"
    "1. Use ONLY information from the Sources block below.\n"
    "2. Cite each claim with the matching [chunk_id] inline, e.g. 'X is Y [doc.md::3]'.\n"
    "3. Be concise (2-4 sentences).\n"
    "4. If the sources don't cover the question, say so plainly."
)


class AnswererAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def answer(self, question: str, sources: list[RetrievedChunk]) -> Answer:
        if not sources:
            return Answer(
                question=question,
                text="No relevant sources found in the index.",
                citations=[],
                sources=[],
            )
        sources_block = "\n\n".join(
            f"[{rc.chunk.chunk_id}] {rc.chunk.heading}\n{rc.chunk.text}"
            for rc in sources
        )
        user = f"Question: {question}\n\nSources:\n{sources_block}"
        try:
            text = await self.llm.chat(ANSWERER_SYSTEM, user, max_tokens=600)
        except Exception as e:
            text = f"(generation failed: {e})"
        cited = self._extract_citations(text)
        # only keep citations that exist in sources
        valid_ids = {rc.chunk.chunk_id for rc in sources}
        cited = [c for c in cited if c in valid_ids]
        return Answer(
            question=question,
            text=text,
            citations=cited,
            sources=sources,
        )

    @staticmethod
    def _extract_citations(text: str) -> list[str]:
        ids = re.findall(r"\[([^\]\s][^\]]*?::\d+)\]", text)
        # dedupe preserving order
        seen: set[str] = set()
        out: list[str] = []
        for cid in ids:
            if cid not in seen:
                seen.add(cid)
                out.append(cid)
        return out
