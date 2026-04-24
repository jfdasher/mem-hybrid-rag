from __future__ import annotations

from typing import Literal
from uuid import UUID

from sqlalchemy import Engine, text

from .embedders import Embedder
from .fusion import rrf
from .ingest import _emb_str
from .schema import Chunk, Filters, row_to_chunk


def _compile_filters(filters: Filters | None, params: dict[str, object]) -> list[str]:
    if filters is None:
        return []
    clauses: list[str] = []
    if filters.document_id is not None:
        params["document_id"] = filters.document_id
        clauses.append("document_id = :document_id")
    if filters.ingested_at_from is not None:
        params["ingested_at_from"] = filters.ingested_at_from
        clauses.append("ingested_at >= :ingested_at_from")
    if filters.ingested_at_to is not None:
        params["ingested_at_to"] = filters.ingested_at_to
        clauses.append("ingested_at <= :ingested_at_to")
    if filters.tags:
        params["filter_tags"] = filters.tags
        clauses.append("tags && (:filter_tags)::text[]")
    return clauses


def retrieve(
    engine: Engine,
    embedder: Embedder,
    query: str,
    *,
    mode: Literal["semantic", "bm25", "hybrid"] = "hybrid",
    k: int = 5,
    filters: Filters | None = None,
) -> list[Chunk]:
    """Retrieve the top-*k* chunks matching *query* using the given *mode*."""
    if mode == "semantic":
        return _retrieve_semantic(engine, embedder, query, k=k, filters=filters)
    if mode == "bm25":
        return _retrieve_bm25(engine, query, k=k, filters=filters)
    return _retrieve_hybrid(engine, embedder, query, k=k, filters=filters)


def _retrieve_semantic(
    engine: Engine,
    embedder: Embedder,
    query: str,
    *,
    k: int,
    filters: Filters | None,
) -> list[Chunk]:
    query_emb = embedder.embed([query])[0]
    params: dict[str, object] = {"emb": _emb_str(query_emb), "k": k}
    where_clauses = _compile_filters(filters, params)
    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
    sql = text(f"""
        SELECT
            id, text, document_id, tags, metadata, ingested_at,
            1 - (embedding <=> (:emb)::vector) AS score
        FROM chunks
        {where_sql}
        ORDER BY embedding <=> (:emb)::vector
        LIMIT :k
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [row_to_chunk(r) for r in rows]


def _retrieve_bm25(
    engine: Engine,
    query: str,
    *,
    k: int,
    filters: Filters | None,
) -> list[Chunk]:
    params: dict[str, object] = {"query": query, "k": k}
    where_clauses = _compile_filters(filters, params)
    # tsv column is GENERATED so we can reference it directly
    where_clauses.append("tsv @@ plainto_tsquery('english', :query)")
    where_sql = "WHERE " + " AND ".join(where_clauses)
    sql = text(f"""
        SELECT
            id, text, document_id, tags, metadata, ingested_at,
            ts_rank_cd(tsv, plainto_tsquery('english', :query)) AS score
        FROM chunks
        {where_sql}
        ORDER BY score DESC
        LIMIT :k
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [row_to_chunk(r) for r in rows]


def _retrieve_hybrid(
    engine: Engine,
    embedder: Embedder,
    query: str,
    *,
    k: int,
    filters: Filters | None,
) -> list[Chunk]:
    # Gather more candidates than needed so RRF has enough to work with
    candidate_k = k * 3

    sem_chunks = _retrieve_semantic(engine, embedder, query, k=candidate_k, filters=filters)
    bm25_chunks = _retrieve_bm25(engine, query, k=candidate_k, filters=filters)

    sem_ids: list[UUID] = [c.id for c in sem_chunks]
    bm25_ids: list[UUID] = [c.id for c in bm25_chunks]

    fused_ids = rrf([sem_ids, bm25_ids])[:k]
    if not fused_ids:
        return []

    # Build a lookup from both result sets
    by_id: dict[UUID, Chunk] = {c.id: c for c in sem_chunks}
    by_id.update({c.id: c for c in bm25_chunks})

    # Fetch any IDs that appeared in bm25 only (already in by_id), then return
    # in RRF order with the rrf_score attached
    rrf_scores = _compute_rrf_scores([sem_ids, bm25_ids])
    result: list[Chunk] = []
    for uid in fused_ids:
        base = by_id.get(uid)
        if base is None:
            continue
        # Replace score field with the rrf_score for the caller's convenience
        ranked = Chunk(
            id=base.id,
            text=base.text,
            document_id=base.document_id,
            tags=base.tags,
            metadata=base.metadata,
            ingested_at=base.ingested_at,
            score=rrf_scores[uid],
            rrf_score=rrf_scores[uid],
        )
        result.append(ranked)
    return result


def _compute_rrf_scores(
    ranked_lists: list[list[UUID]], k: int = 60
) -> dict[UUID, float]:
    scores: dict[UUID, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores
