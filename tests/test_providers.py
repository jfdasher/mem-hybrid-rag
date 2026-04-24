from __future__ import annotations

import pytest
from sqlalchemy import Engine, text

from hybridrag import LocalEmbedder, OpenAIEmbedder
from hybridrag.embedders import Embedder
from hybridrag.ingest import ingest
from hybridrag.retrieve import retrieve
from hybridrag.schema import create_schema

pytestmark = [pytest.mark.xdist_group("database"), pytest.mark.usefixtures("clean_db")]


def test_embedders_implement_abc(
    local_embedder: LocalEmbedder, openai_embedder: OpenAIEmbedder
) -> None:
    assert isinstance(local_embedder, Embedder)
    assert isinstance(openai_embedder, Embedder)


def test_embedder_dimension_matches_output(
    local_embedder: LocalEmbedder, openai_embedder: OpenAIEmbedder
) -> None:
    for emb in (local_embedder, openai_embedder):
        vecs = emb.embed(["test sentence"])
        assert len(vecs[0]) == emb.dimension


def test_same_query_different_providers_agree_on_top_category(
    engine: Engine,
    local_embedder: LocalEmbedder,
    openai_embedder: OpenAIEmbedder,
) -> None:
    """Both providers should rank the same topic first for a simple query."""
    corpus = [
        ("Dogs are friendly mammals that love to play fetch", "dogs"),
        ("Cats are independent felines that prefer solitude", "cats"),
        ("Cars are wheeled vehicles powered by internal combustion", "cars"),
    ]
    try:
        for provider in (local_embedder, openai_embedder):
            with engine.connect() as conn:
                conn.execute(text("DROP TABLE IF EXISTS chunks"))
                conn.commit()
            create_schema(engine, provider.dimension)

            for content, doc_id in corpus:
                ingest(engine, provider, content, document_id=doc_id)

            results = retrieve(engine, provider, "puppy dog", mode="semantic", k=1)
            assert results[0].document_id == "dogs"
    finally:
        # Restore to local-embedder dimension for remaining tests
        with engine.connect() as conn:
            conn.execute(text("DROP TABLE IF EXISTS chunks"))
            conn.commit()
        create_schema(engine, local_embedder.dimension)
