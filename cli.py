"""CLI."""
from __future__ import annotations
import asyncio
import json
from pathlib import Path
import typer
from rich.console import Console
from rich.markdown import Markdown
from .pipeline import build_index, ask as pipeline_ask

app = typer.Typer(help="DocSlice — RAG-as-a-Service multi-agent")
console = Console()


@app.command()
def index(
    folder: str = typer.Argument(..., help="folder of .md / .pdf / .txt"),
    index_dir: str = typer.Option(None, "--index-dir", help="override index dir"),
):
    """Chunk + embed a folder of docs."""
    p = Path(folder)
    if not p.exists() or not p.is_dir():
        console.print(f"[red]folder not found: {folder}[/]")
        raise typer.Exit(1)
    console.print(f"[cyan]ngeproses {folder}...[/]")
    indexed = build_index(p, index_dir=index_dir)
    if not indexed:
        console.print("[yellow]ngga ada chunk yang ke-extract — cek isi folder[/]")
        raise typer.Exit(1)
    docs = sorted({ic.chunk.doc_id for ic in indexed})
    dim = len(indexed[0].embedding) if indexed else 0
    console.print(
        f"[green]beres → {len(indexed)} chunks dari {len(docs)} dokumen "
        f"(dim={dim}) → tersimpan ke .docslice_index/[/]"
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="natural language question"),
    k: int = typer.Option(5, "--k", help="top-k chunks to retrieve"),
    index_dir: str = typer.Option(None, "--index-dir"),
    json_output: bool = typer.Option(False, "--json", help="emit raw JSON"),
):
    """Ask a question against the indexed corpus."""
    ans = asyncio.run(pipeline_ask(question, k=k, index_dir=index_dir))
    if json_output:
        console.print(json.dumps({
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
                }
                for rc in ans.sources
            ],
            "error": ans.error,
        }, indent=2, default=str))
        return

    if ans.error:
        console.print(f"[red]error: {ans.error}[/]")
        raise typer.Exit(1)

    console.print(f"[bold cyan]Q:[/] {ans.question}\n")
    if ans.hyde_query:
        console.print("[dim]HyDE expansion:[/]")
        console.print(f"[dim]{ans.hyde_query}[/]\n")
    console.print("[bold cyan]Jawaban:[/]")
    console.print(Markdown(ans.text))
    if ans.citations:
        console.print(f"\n[bold cyan]Sitasi:[/] {', '.join(ans.citations)}")
    if ans.sources:
        console.print("\n[bold cyan]Sumber teratas:[/]")
        for rc in ans.sources:
            tag = rc.chunk.heading or rc.chunk.doc_id
            # escape square brackets so Rich doesn't treat [chunk_id] as markup
            cid = rc.chunk.chunk_id.replace("[", "\\[")
            console.print(
                f"  • \\[{cid}] {tag} "
                f"(score={rc.score:.3f}, dense={rc.dense_score:.3f}, sparse={rc.sparse_score:.3f})"
            )


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8091, "--port"),
):
    """Run the FastAPI server."""
    import uvicorn
    uvicorn.run("docslice.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
