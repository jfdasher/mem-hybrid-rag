from __future__ import annotations

import os
from typing import Annotated

import typer
from sqlalchemy import Engine, create_engine

from .embedders import Embedder, LocalEmbedder, OpenAIEmbedder
from .ingest import ingest, ingest_directory
from .retrieve import retrieve
from .schema import Filters, create_schema

app = typer.Typer(help="hybridrag — hybrid semantic + BM25 RAG over Postgres")


def _get_components() -> tuple[Engine, Embedder]:
    url = os.environ.get("HYBRIDRAG_DATABASE_URL")
    if not url:
        typer.echo("HYBRIDRAG_DATABASE_URL is not set.", err=True)
        raise typer.Exit(1)

    embedder: Embedder
    embedder_name = os.environ.get("HYBRIDRAG_EMBEDDER", "local").lower()
    if embedder_name == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            typer.echo("OPENAI_API_KEY is not set.", err=True)
            raise typer.Exit(1)
        embedder = OpenAIEmbedder(api_key=api_key)
    else:
        embedder = LocalEmbedder()

    engine = create_engine(url)
    create_schema(engine, embedder.dimension)
    return engine, embedder


@app.command()
def ingest_cmd(
    content: Annotated[str, typer.Argument(help="Text to ingest")],
    doc_id: Annotated[str | None, typer.Option("--doc-id")] = None,
    tag: Annotated[list[str], typer.Option("--tag")] = [],  # noqa: B006
) -> None:
    """Ingest a single text string."""
    engine, embedder = _get_components()
    uid = ingest(engine, embedder, content, document_id=doc_id, tags=list(tag))
    typer.echo(str(uid))


@app.command(name="ingest-dir")
def ingest_dir_cmd(
    path: Annotated[str, typer.Argument(help="Directory to walk")],
    chunk_size: Annotated[int, typer.Option("--chunk-size")] = 512,
    overlap: Annotated[int, typer.Option("--overlap")] = 64,
    no_recursive: Annotated[bool, typer.Option("--no-recursive")] = False,
    tag: Annotated[list[str], typer.Option("--tag")] = [],  # noqa: B006
) -> None:
    """Recursively ingest all supported files under a directory."""
    engine, embedder = _get_components()
    ids = ingest_directory(
        engine,
        embedder,
        path,
        chunk_size=chunk_size,
        overlap=overlap,
        recursive=not no_recursive,
        tags=list(tag) or None,
    )
    typer.echo(f"Ingested {len(ids)} chunks.")


@app.command()
def query(
    text: Annotated[str, typer.Argument(help="Query string")],
    k: Annotated[int, typer.Option("--k")] = 5,
    mode: Annotated[str, typer.Option("--mode")] = "hybrid",
    doc_id: Annotated[str | None, typer.Option("--doc-id")] = None,
    tag: Annotated[list[str], typer.Option("--tag")] = [],  # noqa: B006
) -> None:
    """Query the store. --mode: semantic | bm25 | hybrid"""
    if mode not in ("semantic", "bm25", "hybrid"):
        typer.echo(f"Unknown mode {mode!r}. Choose: semantic, bm25, hybrid", err=True)
        raise typer.Exit(1)

    engine, embedder = _get_components()
    filters = Filters(document_id=doc_id, tags=list(tag) or None)
    chunks = retrieve(
        engine,
        embedder,
        text,
        mode=mode,  # type: ignore[arg-type]
        k=k,
        filters=filters,
    )

    if not chunks:
        typer.echo("No results.")
        return
    for chunk in chunks:
        snippet = chunk.text[:120].replace("\n", " ")
        typer.echo(f"[{chunk.score:.4f}] {snippet}")
