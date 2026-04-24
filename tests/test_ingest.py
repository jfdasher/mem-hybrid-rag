from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

from hybridrag import LocalEmbedder
from hybridrag.ingest import ingest

pytestmark = [pytest.mark.xdist_group("database"), pytest.mark.usefixtures("clean_db")]


def test_ingest_returns_uuid(engine: Engine, local_embedder: LocalEmbedder) -> None:
    uid = ingest(engine, local_embedder, "hello world")
    assert isinstance(uid, UUID)


def test_ingest_each_call_returns_new_id(engine: Engine, local_embedder: LocalEmbedder) -> None:
    a = ingest(engine, local_embedder, "same text")
    b = ingest(engine, local_embedder, "same text")
    assert a != b


def test_ingest_stores_original_text_unchanged(
    engine: Engine, local_embedder: LocalEmbedder
) -> None:
    original = "  Dogs\tlove\nnewlines  "
    uid = ingest(engine, local_embedder, original)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT text FROM chunks WHERE id = :id"), {"id": str(uid)}
        ).fetchone()
    assert row is not None
    assert row[0] == original


def test_ingest_default_tags_is_empty(engine: Engine, local_embedder: LocalEmbedder) -> None:
    uid = ingest(engine, local_embedder, "no tags here")
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT tags FROM chunks WHERE id = :id"), {"id": str(uid)}
        ).fetchone()
    assert row is not None
    assert row[0] == []


def test_ingest_defaults_ingested_at_to_now(
    engine: Engine, local_embedder: LocalEmbedder
) -> None:
    before = datetime.now(tz=UTC)
    uid = ingest(engine, local_embedder, "timestamp test")
    after = datetime.now(tz=UTC)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT ingested_at FROM chunks WHERE id = :id"), {"id": str(uid)}
        ).fetchone()
    assert row is not None
    ts = row[0]
    if ts.tzinfo is None:
        import pytz  # type: ignore[import-untyped]
        ts = pytz.utc.localize(ts)
    assert before <= ts <= after


@pytest.mark.parametrize("tags", [["a"], ["x", "y", "z"]])
def test_ingest_stores_tags(
    engine: Engine, local_embedder: LocalEmbedder, tags: list[str]
) -> None:
    uid = ingest(engine, local_embedder, "tagged content", tags=tags)
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT tags FROM chunks WHERE id = :id"), {"id": str(uid)}
        ).fetchone()
    assert row is not None
    assert sorted(row[0]) == sorted(tags)
