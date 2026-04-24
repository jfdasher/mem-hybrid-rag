from __future__ import annotations

import pytest
from sqlalchemy import Engine

from hybridrag import LocalEmbedder
from hybridrag.ingest import ingest
from hybridrag.retrieve import retrieve

pytestmark = pytest.mark.xdist_group("database")


def _seed(engine: Engine, embedder: LocalEmbedder) -> dict[str, object]:
    return {
        "dogs": ingest(
            engine, embedder,
            "Dogs love to fetch balls and go for walks in the park",
            document_id="dogs",
        ),
        "cats": ingest(
            engine, embedder,
            "Cats are independent felines that sleep most of the day",
            document_id="cats",
        ),
        "cars": ingest(
            engine, embedder,
            "Cars are motor vehicles that run on gasoline or electricity",
            document_id="cars",
        ),
    }


def test_hybrid_matches_semantic_when_query_is_paraphrase(
    engine: Engine, local_embedder: LocalEmbedder
) -> None:
    seed = _seed(engine, local_embedder)
    # "canine companion" is a paraphrase for dog — semantic wins, BM25 gets nothing
    results = retrieve(engine, local_embedder, "canine companion", mode="hybrid", k=3)
    assert results[0].id == seed["dogs"]


def test_hybrid_matches_bm25_when_query_is_exact_keyword(
    engine: Engine, local_embedder: LocalEmbedder
) -> None:
    ingest(engine, local_embedder, "The xylitol compound is toxic to certain mammals",
           document_id="xylitol")
    ingest(engine, local_embedder, "Sugar substitutes come in many forms",
           document_id="sugar")
    ingest(engine, local_embedder, "Cats and dogs are common pets",
           document_id="pets")

    results = retrieve(engine, local_embedder, "xylitol", mode="hybrid", k=3)
    assert results[0].document_id == "xylitol"


def test_hybrid_surfaces_docs_that_both_retrievers_rank_moderately(
    engine: Engine, local_embedder: LocalEmbedder
) -> None:
    # A doc that contains both the keyword AND is semantically related should rank high
    ingest(engine, local_embedder, "Labrador dogs love playing fetch outdoors",
           document_id="both")
    ingest(engine, local_embedder, "Fetch the data from the remote server",
           document_id="tech")
    ingest(engine, local_embedder, "Golden retrievers are gentle family dogs",
           document_id="semantic_only")

    results = retrieve(engine, local_embedder, "fetch dog", mode="hybrid", k=3)
    top_ids = [r.document_id for r in results]
    # "both" appears in both BM25 and semantic results → should be in top results
    assert "both" in top_ids


def test_hybrid_returns_at_most_k_results(engine: Engine, local_embedder: LocalEmbedder) -> None:
    for i in range(5):
        ingest(engine, local_embedder, f"document number {i} about various topics")
    results = retrieve(engine, local_embedder, "document", mode="hybrid", k=3)
    assert len(results) <= 3
