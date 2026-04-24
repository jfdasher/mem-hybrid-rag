from __future__ import annotations

import pytest
from sqlalchemy import Engine

from hybridrag import LocalEmbedder
from hybridrag.retrieve import retrieve

pytestmark = [pytest.mark.xdist_group("database"), pytest.mark.usefixtures("clean_db")]


def test_retrieve_nearest_neighbor_matches_seeded_concept(
    engine: Engine,
    local_embedder: LocalEmbedder,
    seeded_dogs_cats_cars: dict[str, object],
) -> None:
    results = retrieve(engine, local_embedder, "puppy", mode="semantic", k=3)
    assert results[0].id == seeded_dogs_cats_cars["dogs"]


def test_retrieve_respects_k(
    engine: Engine,
    local_embedder: LocalEmbedder,
    seeded_dogs_cats_cars: dict[str, object],
) -> None:
    for k in (1, 2):
        results = retrieve(engine, local_embedder, "animal", mode="semantic", k=k)
        assert len(results) == k


def test_retrieve_returns_scores_descending(
    engine: Engine,
    local_embedder: LocalEmbedder,
    seeded_dogs_cats_cars: dict[str, object],
) -> None:
    results = retrieve(engine, local_embedder, "pet", mode="semantic", k=3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_on_empty_table_returns_empty_list(
    engine: Engine,
    local_embedder: LocalEmbedder,
) -> None:
    results = retrieve(engine, local_embedder, "anything", mode="semantic", k=5)
    assert results == []
