from __future__ import annotations

import os
from uuid import UUID

import filelock
import pytest
from sqlalchemy import Engine, create_engine, text
from testcontainers.postgres import PostgresContainer

from hybridrag import LocalEmbedder, OpenAIEmbedder, create_schema
from hybridrag.ingest import ingest

POSTGRES_IMAGE = "pgvector/pgvector:pg16"
_LOCAL_DIM = 384


@pytest.fixture(scope="session")
def worker_id(request: pytest.FixtureRequest) -> str:
    if hasattr(request.config, "workerinput"):
        return request.config.workerinput.get("workerid", "master")  # type: ignore[union-attr]
    return "master"


@pytest.fixture(scope="session")
def pg(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> str:
    root_tmp = (
        tmp_path_factory.getbasetemp().parent
        if worker_id != "master"
        else tmp_path_factory.getbasetemp()
    )
    lock_file = root_tmp / "pg_setup.lock"
    url_file = root_tmp / "pg_url.txt"

    with filelock.FileLock(str(lock_file)):
        if url_file.exists():
            return url_file.read_text().strip()
        container = PostgresContainer(image=POSTGRES_IMAGE)
        container.start()
        url = container.get_connection_url()
        url_file.write_text(url)
        return url


@pytest.fixture(scope="session")
def engine(pg: str) -> Engine:
    e = create_engine(pg)
    create_schema(e, _LOCAL_DIM)
    return e


@pytest.fixture(scope="session")
def local_embedder() -> LocalEmbedder:
    return LocalEmbedder()


@pytest.fixture(scope="session")
def openai_embedder() -> OpenAIEmbedder:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        pytest.skip("OPENAI_API_KEY not set")
    return OpenAIEmbedder(api_key=key)


@pytest.fixture
def clean_db(engine: Engine) -> object:
    yield
    with engine.connect() as conn:
        conn.execute(text("TRUNCATE chunks"))
        conn.commit()


@pytest.fixture
def seeded_dogs_cats_cars(engine: Engine, local_embedder: LocalEmbedder) -> dict[str, UUID]:
    return {
        "dogs": ingest(
            engine,
            local_embedder,
            "Dogs love to fetch balls and go for walks",
            document_id="doc-dogs",
            tags=["animals", "dogs"],
        ),
        "cats": ingest(
            engine,
            local_embedder,
            "Cats are independent and sleep most of the day",
            document_id="doc-cats",
            tags=["animals", "cats"],
        ),
        "cars": ingest(
            engine,
            local_embedder,
            "Cars run on gasoline and need engine oil changes",
            document_id="doc-cars",
            tags=["vehicles"],
        ),
    }
