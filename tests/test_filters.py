from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine

from hybridrag import Filters, LocalEmbedder
from hybridrag.ingest import ingest
from hybridrag.retrieve import retrieve

pytestmark = [pytest.mark.xdist_group("database"), pytest.mark.usefixtures("clean_db")]


def test_filter_by_document_id_narrows_results(
    engine: Engine,
    local_embedder: LocalEmbedder,
    seeded_dogs_cats_cars: dict[str, object],
) -> None:
    results = retrieve(
        engine, local_embedder, "animal", mode="semantic", k=5,
        filters=Filters(document_id="doc-dogs"),
    )
    assert all(r.document_id == "doc-dogs" for r in results)
    assert len(results) == 1


def test_filter_by_tag_or_semantics(
    engine: Engine,
    local_embedder: LocalEmbedder,
    seeded_dogs_cats_cars: dict[str, object],
) -> None:
    results = retrieve(
        engine, local_embedder, "animal", mode="semantic", k=5,
        filters=Filters(tags=["animals"]),
    )
    ids = {r.id for r in results}
    assert seeded_dogs_cats_cars["dogs"] in ids
    assert seeded_dogs_cats_cars["cats"] in ids
    assert seeded_dogs_cats_cars["cars"] not in ids


def test_filter_by_ingested_at_range(
    engine: Engine, local_embedder: LocalEmbedder
) -> None:
    before = datetime.now(tz=UTC)
    uid = ingest(engine, local_embedder, "new content for time filter")
    after = datetime.now(tz=UTC)

    results_in = retrieve(
        engine, local_embedder, "content", mode="semantic", k=5,
        filters=Filters(ingested_at_from=before, ingested_at_to=after),
    )
    assert any(r.id == uid for r in results_in)

    results_out = retrieve(
        engine, local_embedder, "content", mode="semantic", k=5,
        filters=Filters(ingested_at_to=before - timedelta(seconds=1)),
    )
    assert all(r.id != uid for r in results_out)


def test_filter_combination_is_and(
    engine: Engine,
    local_embedder: LocalEmbedder,
    seeded_dogs_cats_cars: dict[str, object],
) -> None:
    # doc-dogs is tagged animals; combine doc_id + wrong tag → no results
    results = retrieve(
        engine, local_embedder, "animal", mode="semantic", k=5,
        filters=Filters(document_id="doc-dogs", tags=["vehicles"]),
    )
    assert results == []
