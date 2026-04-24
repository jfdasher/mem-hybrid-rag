from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

from sqlalchemy import Engine, text

from .chunker import word_chunks
from .embedders import Embedder
from .parsers import parse as parse_file


def _emb_str(embedding: list[float]) -> str:
    return "[" + ",".join(str(x) for x in embedding) + "]"


def ingest(
    engine: Engine,
    embedder: Embedder,
    content: str,
    *,
    document_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> UUID:
    """Embed *content* and insert one row into the chunks table."""
    embedding = embedder.embed([content])[0]
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO chunks (text, embedding, document_id, tags, metadata)
                VALUES (:text, (:embedding)::vector, :document_id, :tags, :metadata)
                RETURNING id
                """
            ),
            {
                "text": content,
                "embedding": _emb_str(embedding),
                "document_id": document_id,
                "tags": tags or [],
                "metadata": json.dumps(metadata or {}),
            },
        ).fetchone()
        conn.commit()
    assert row is not None
    return UUID(str(row[0]))


def ingest_directory(
    engine: Engine,
    embedder: Embedder,
    path: str | Path,
    *,
    chunk_size: int = 512,
    overlap: int = 64,
    recursive: bool = True,
    tags: list[str] | None = None,
) -> list[UUID]:
    """Walk *path*, parse supported files, chunk, and ingest each chunk.

    Each file's chunks share a ``document_id`` equal to the file's path
    relative to *path*.  The absolute source path is stored in ``metadata``.
    """
    root = Path(path).resolve()
    glob = "**/*" if recursive else "*"
    ids: list[UUID] = []

    for file_path in sorted(root.glob(glob)):
        if not file_path.is_file():
            continue
        try:
            text_content = parse_file(file_path)
        except ValueError:
            continue  # unsupported extension — skip silently

        chunks = word_chunks(text_content, chunk_size=chunk_size, overlap=overlap)
        doc_id = str(file_path.relative_to(root))
        meta: dict[str, object] = {"source_path": str(file_path)}

        for chunk in chunks:
            if not chunk.strip():
                continue
            uid = ingest(
                engine,
                embedder,
                chunk,
                document_id=doc_id,
                tags=tags,
                metadata=meta,
            )
            ids.append(uid)

    return ids
