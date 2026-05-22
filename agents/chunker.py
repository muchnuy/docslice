"""ChunkerAgent — semantic + heading-aware chunking.

Strategy:
- Read .md or .pdf files (others as plain text).
- Split on heading lines (markdown #/##/### or ALL-CAPS lines for PDFs).
- Within each section, split into paragraphs.
- Pack paragraphs greedily up to ~chunk_tokens (rough = words / 0.75).
- Track heading lineage in chunk.heading.
- Each chunk gets a stable id "<doc_id>::<n>".
"""
from __future__ import annotations
import re
from pathlib import Path
from ..core.types import Chunk
from ..core.config import settings


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = []
            for page in reader.pages:
                try:
                    pages.append(page.extract_text() or "")
                except Exception:
                    pages.append("")
            return "\n\n".join(pages)
        except Exception as e:
            return f""  # silently skip unreadable PDFs
    # default: text
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="ignore")


def _est_tokens(text: str) -> int:
    """Rough token estimate: ~0.75 tokens per word."""
    words = len(text.split())
    return int(words / 0.75) if words else 0


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Return list of (heading_lineage, body_text).

    Tracks markdown heading depth so 'Background > LoRA' gets stitched.
    """
    if not text.strip():
        return []
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    cursor = 0
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())]

    # body before first heading
    if matches[0].start() > 0:
        pre = text[: matches[0].start()].strip()
        if pre:
            sections.append(("", pre))

    for i, m in enumerate(matches):
        level = len(m.group(1))
        title = m.group(2).strip()
        # pop stack to current level
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        lineage = " > ".join(t for _, t in stack)
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((lineage, body))
    return sections


def _split_paragraphs(text: str) -> list[str]:
    paras = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paras if p.strip()]


def _pack_paragraphs(paras: list[str], target_tokens: int) -> list[str]:
    """Greedy pack paragraphs into chunks of ~target_tokens."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_tok = 0
    for p in paras:
        ptok = _est_tokens(p)
        # if a single paragraph exceeds target, hard-split on sentences
        if ptok > target_tokens and not buf:
            chunks.extend(_split_long_paragraph(p, target_tokens))
            continue
        if buf and buf_tok + ptok > target_tokens:
            chunks.append("\n\n".join(buf))
            buf = [p]
            buf_tok = ptok
        else:
            buf.append(p)
            buf_tok += ptok
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _split_long_paragraph(p: str, target: int) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+", p)
    out: list[str] = []
    buf: list[str] = []
    tok = 0
    for s in sents:
        st = _est_tokens(s)
        if buf and tok + st > target:
            out.append(" ".join(buf))
            buf = [s]
            tok = st
        else:
            buf.append(s)
            tok += st
    if buf:
        out.append(" ".join(buf))
    return out


class ChunkerAgent:
    def __init__(self, target_tokens: int | None = None):
        self.target_tokens = target_tokens or settings.chunk_tokens

    def chunk_folder(self, folder: str | Path) -> list[Chunk]:
        folder = Path(folder)
        chunks: list[Chunk] = []
        files = sorted(
            [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in (".md", ".markdown", ".txt", ".pdf")]
        )
        for f in files:
            chunks.extend(self.chunk_file(f))
        return chunks

    def chunk_file(self, path: str | Path) -> list[Chunk]:
        path = Path(path)
        doc_id = path.name
        text = _read_file(path)
        if not text.strip():
            return []
        sections = _split_into_sections(text)
        out: list[Chunk] = []
        n = 0
        cursor = 0
        for heading, body in sections:
            paras = _split_paragraphs(body)
            packed = _pack_paragraphs(paras, self.target_tokens)
            for chunk_text in packed:
                start = text.find(chunk_text, cursor) if chunk_text in text[cursor:] else cursor
                end = start + len(chunk_text)
                cursor = end
                out.append(Chunk(
                    chunk_id=f"{doc_id}::{n}",
                    doc_id=doc_id,
                    heading=heading,
                    text=chunk_text,
                    char_start=max(start, 0),
                    char_end=max(end, 0),
                    token_estimate=_est_tokens(chunk_text),
                ))
                n += 1
        return out
