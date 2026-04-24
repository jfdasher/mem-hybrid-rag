from __future__ import annotations

import pytest
from sqlalchemy import Engine

from hybridrag import Filters, LocalEmbedder
from hybridrag.ingest import ingest
from hybridrag.retrieve import retrieve

pytestmark = [pytest.mark.xdist_group("database"), pytest.mark.usefixtures("clean_db")]


def test_bm25_finds_rare_term_that_semantic_misses(
    engine: Engine, local_embedder: LocalEmbedder
) -> None:
    # "Zygomorphic" is an unusual botanical term; semantic search would miss it
    # by paraphrase, but BM25 should find the document containing it exactly.
    ingest(engine, local_embedder, "The zygomorphic flower has bilateral symmetry",
           document_id="rare")
    ingest(engine, local_embedder, "Flowers bloom in spring and attract bees",
           document_id="common")
    ingest(engine, local_embedder, "Plants use photosynthesis to produce energy",
           document_id="plant")

    results = retrieve(engine, local_embedder, "zygomorphic", mode="bm25", k=3)
    assert results[0].document_id == "rare"


def test_bm25_returns_rank_ordering(engine: Engine, local_embedder: LocalEmbedder) -> None:
    ingest(engine, local_embedder, "dog dog dog retrieval retrieval", document_id="high")
    ingest(engine, local_embedder, "dog retrieval once", document_id="mid")
    ingest(engine, local_embedder, "cat and mouse play together", document_id="low")

    results = retrieve(engine, local_embedder, "dog retrieval", mode="bm25", k=3)
    ids = [r.document_id for r in results]
    # high should come before mid (more term occurrences)
    assert ids.index("high") < ids.index("mid")


def test_bm25_respects_filters(engine: Engine, local_embedder: LocalEmbedder) -> None:
    ingest(engine, local_embedder, "engine oil change schedule",
           document_id="car", tags=["vehicles"])
    ingest(engine, local_embedder, "engine of a steam locomotive",
           document_id="train", tags=["transport"])

    results = retrieve(
        engine, local_embedder, "engine",
        mode="bm25", k=5,
        filters=Filters(tags=["vehicles"]),
    )
    assert all(r.document_id == "car" for r in results)


def test_bm25_no_match_returns_empty(engine: Engine, local_embedder: LocalEmbedder) -> None:
    ingest(engine, local_embedder, "completely unrelated content about cats")

    results = retrieve(engine, local_embedder, "supercalifragilisticexpialidocious",
                       mode="bm25", k=5)
    assert results == []
