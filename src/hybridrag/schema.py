from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, text


@dataclass(frozen=True)
class Chunk:
    id: UUID
    text: str
    document_id: str | None
    tags: list[str]
    metadata: dict[str, object]
    ingested_at: datetime
    score: float  # cosine similarity for semantic; ts_rank for bm25; rrf score for hybrid
    rrf_score: float | None = None


@dataclass
class Filters:
    document_id: str | None = None
    ingested_at_from: datetime | None = None
    ingested_at_to: datetime | None = None
    tags: list[str] | None = None  # OR-match: any tag overlaps


def create_schema(engine: Engine, dimension: int) -> None:
    """Create the chunks table bound to *dimension*, including tsvector for BM25."""
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(
            text(f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    text        TEXT NOT NULL,
                    embedding   VECTOR({dimension}) NOT NULL,
                    tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
                    document_id TEXT,
                    tags        TEXT[] NOT NULL DEFAULT '{{}}',
                    metadata    JSONB NOT NULL DEFAULT '{{}}',
                    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
        )
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_chunks_ingested_at ON chunks(ingested_at)")
        )
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_chunks_document_id ON chunks(document_id)")
        )
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_chunks_tags ON chunks USING GIN(tags)")
        )
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_chunks_tsv ON chunks USING GIN(tsv)")
        )
        conn.commit()


def create_hnsw_index(engine: Engine, m: int = 16, ef_construction: int = 64) -> None:
    """Add an HNSW index on the embedding column."""
    with engine.connect() as conn:
        conn.execute(
            text(
                f"CREATE INDEX IF NOT EXISTS ix_chunks_hnsw ON chunks "
                f"USING hnsw (embedding vector_cosine_ops) "
                f"WITH (m={m}, ef_construction={ef_construction})"
            )
        )
        conn.commit()


def drop_hnsw_index(engine: Engine) -> None:
    """Drop the HNSW index (used by benchmark harness to reset between runs)."""
    with engine.connect() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_chunks_hnsw"))
        conn.commit()


def create_ivfflat_index(engine: Engine, lists: int = 100) -> None:
    """Add an IVFFlat index on the embedding column."""
    with engine.connect() as conn:
        conn.execute(
            text(
                f"CREATE INDEX IF NOT EXISTS ix_chunks_ivfflat ON chunks "
                f"USING ivfflat (embedding vector_cosine_ops) "
                f"WITH (lists={lists})"
            )
        )
        conn.commit()


def drop_vector_indexes(engine: Engine) -> None:
    """Drop both HNSW and IVFFlat indexes."""
    with engine.connect() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_chunks_hnsw"))
        conn.execute(text("DROP INDEX IF EXISTS ix_chunks_ivfflat"))
        conn.commit()


def row_to_chunk(row: Any, score_col: str = "score") -> Chunk:
    meta = row.metadata
    if isinstance(meta, str):
        meta = json.loads(meta)
    tags_val = row.tags
    return Chunk(
        id=row.id,
        text=row.text,
        document_id=row.document_id,
        tags=list(tags_val) if tags_val else [],
        metadata=meta,
        ingested_at=row.ingested_at,
        score=float(getattr(row, score_col)),
    )


@dataclass
class _RankedChunk:
    chunk: Chunk
    semantic_rank: int | None = field(default=None)
    bm25_rank: int | None = field(default=None)
