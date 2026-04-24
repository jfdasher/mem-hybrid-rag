from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, text

from hybridrag import LocalEmbedder
from hybridrag.ingest import ingest_directory

pytestmark = [pytest.mark.xdist_group("database"), pytest.mark.usefixtures("clean_db")]


def _write(tmp_path: Path, name: str, content: str, encoding: str = "utf-8") -> Path:
    p = tmp_path / name
    p.write_text(content, encoding=encoding)
    return p


def test_ingest_directory_skips_unknown_extensions(
    engine: Engine, local_embedder: LocalEmbedder, tmp_path: Path
) -> None:
    _write(tmp_path, "keep.txt", "This is a valid text file.")
    _write(tmp_path, "skip.csv", "a,b,c")
    _write(tmp_path, "skip.json", '{"key": "value"}')

    ids = ingest_directory(engine, local_embedder, tmp_path)
    assert len(ids) >= 1

    with engine.connect() as conn:
        sql = text(
            "SELECT metadata->>'source_path' FROM chunks "
            "WHERE metadata->>'source_path' LIKE :pat"
        )
        rows = conn.execute(sql, {"pat": "%.csv"}).fetchall()
    assert rows == []


def test_ingest_directory_preserves_relative_path_in_metadata(
    engine: Engine, local_embedder: LocalEmbedder, tmp_path: Path
) -> None:
    sub = tmp_path / "subdir"
    sub.mkdir()
    _write(sub, "notes.txt", "Some content about memory systems.")

    ingest_directory(engine, local_embedder, tmp_path)

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT document_id FROM chunks")
        ).fetchall()

    doc_ids = [r[0] for r in rows]
    assert any("subdir" in d for d in doc_ids), f"Expected subdir in doc_ids: {doc_ids}"


def test_ingest_handles_utf8_and_latin1(
    engine: Engine, local_embedder: LocalEmbedder, tmp_path: Path
) -> None:
    _write(tmp_path, "utf8.txt", "Ünïcödé chäracters in UTF-8 encoding", encoding="utf-8")
    _write(tmp_path, "latin1.txt", "Caf\xe9 and na\xefve content", encoding="latin-1")

    ids = ingest_directory(engine, local_embedder, tmp_path)
    assert len(ids) == 2


def test_ingest_directory_non_recursive_skips_subdirs(
    engine: Engine, local_embedder: LocalEmbedder, tmp_path: Path
) -> None:
    _write(tmp_path, "top.txt", "Top-level document content")
    sub = tmp_path / "nested"
    sub.mkdir()
    _write(sub, "deep.txt", "Nested document content")

    ids = ingest_directory(engine, local_embedder, tmp_path, recursive=False)
    assert len(ids) == 1  # only top.txt


def test_ingest_directory_sets_document_id_to_relative_path(
    engine: Engine, local_embedder: LocalEmbedder, tmp_path: Path
) -> None:
    _write(tmp_path, "article.txt", "A short article about retrieval systems.")

    ingest_directory(engine, local_embedder, tmp_path)

    with engine.connect() as conn:
        row = conn.execute(text("SELECT document_id FROM chunks LIMIT 1")).fetchone()
    assert row is not None
    assert row[0] == "article.txt"


@pytest.mark.parametrize("chunk_size,overlap", [(5, 1), (10, 3)])
def test_ingest_directory_chunking_produces_multiple_rows(
    engine: Engine,
    local_embedder: LocalEmbedder,
    tmp_path: Path,
    chunk_size: int,
    overlap: int,
) -> None:
    # 30 words, with chunk_size=5 and overlap=1 → multiple chunks
    content = " ".join(f"word{i}" for i in range(30))
    _write(tmp_path, "long.txt", content)

    ids = ingest_directory(engine, local_embedder, tmp_path, chunk_size=chunk_size, overlap=overlap)
    assert len(ids) > 1
