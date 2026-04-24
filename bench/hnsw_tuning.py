#!/usr/bin/env python3
"""HNSW index-tuning benchmark for mem-hybrid-rag.

Prerequisites:
1. Run fixtures/corpus/fetch_corpus.py to download the reference corpus.
2. Set HYBRIDRAG_DATABASE_URL to a running Postgres instance.

Usage:
    python bench/hnsw_tuning.py

Writes bench/results.md with a markdown table of results.
"""
from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import create_engine, text

# Import after ensuring the package is on the path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from hybridrag.embedders import LocalEmbedder
from hybridrag.ingest import ingest_directory
from hybridrag.retrieve import retrieve
from hybridrag.schema import (
    create_hnsw_index,
    create_ivfflat_index,
    create_schema,
    drop_vector_indexes,
)

CORPUS_DIR = Path(__file__).parent.parent / "fixtures" / "corpus"
RESULTS_MD = Path(__file__).parent / "results.md"
QUERY_SET = [
    "love and marriage in rural England",
    "the white whale obsession",
    "war and peace on the Russian front",
    "elementary my dear Watson",
    "the monster created by science",
    "pride and family honour",
    "sailors on a whaling ship",
    "Napoleon's invasion of Russia",
    "detective solving a mystery",
    "gothic horror and creation",
    "social class in Victorian society",
    "loyalty and betrayal in battle",
    "romance between strangers",
    "sea voyage and adventure",
    "forbidden knowledge and ambition",
    "female independence and wit",
    "revenge and obsession at sea",
    "army officers and strategy",
    "crime and its consequences",
    "scientific experiment gone wrong",
    "courtship rituals and etiquette",
    "survival in harsh conditions",
    "honour and duty in wartime",
    "supernatural encounters at night",
    "family secrets and inheritance",
    "language and miscommunication",
    "pursuit of knowledge and truth",
    "loyalty between companions",
    "identity and transformation",
    "nature versus civilization",
    # filler to reach 100
    "friendship and sacrifice",
    "money and social ambition",
    "loneliness and isolation",
    "fate and destiny intertwined",
    "hope in times of despair",
    "courage in the face of danger",
    "trust and betrayal between friends",
    "memory and nostalgia",
    "power and its corruption",
    "justice and morality",
    "the sea as metaphor",
    "dreams and ambition",
    "grief and loss",
    "redemption and forgiveness",
    "political intrigue at court",
    "the burden of leadership",
    "childhood innocence lost",
    "technological progress and ethics",
    "community and belonging",
    "secrets buried in the past",
    "obsession with perfection",
    "the unknown and the mysterious",
    "letters and correspondence",
    "revolution and social change",
    "comedy of manners",
    "tragedy of miscommunication",
    "the wilderness and exploration",
    "domestic life and its tensions",
    "intellectual versus emotional",
    "coming of age and growth",
    "class conflict and resentment",
    "honor in a lawless land",
    "science versus superstition",
    "love letters and declarations",
    "the city and its dangers",
    "history repeating itself",
    "leadership and its sacrifices",
    "the ocean's vastness",
    "philosophical debates about life",
    "faith and doubt",
    "exile and return",
    "the artist and inspiration",
    "jealousy and envy",
    "rivalry between brothers",
    "motherhood and sacrifice",
    "legacy and reputation",
    "betrayal of trust",
    "the search for meaning",
    "darkness within human nature",
    "small acts of kindness",
    "the weight of guilt",
    "ambition leading to ruin",
    "moral dilemmas and choices",
    "the price of freedom",
    "old age and wisdom",
    "curiosity and exploration",
    "tradition versus modernity",
    "the passing of time",
    "hunger and poverty",
    "beauty and its impermanence",
    "language and power",
    "the outsider perspective",
    "ritual and ceremony",
    "violence and its aftermath",
    "education and enlightenment",
    "silence and what is unsaid",
    "the hero's journey",
    "home and belonging",
][:100]


@dataclass
class IndexConfig:
    label: str
    setup_fn: object  # callable(engine) -> None


def _no_index(engine: object) -> None:
    drop_vector_indexes(engine)  # type: ignore[arg-type]


def _ivfflat(engine: object) -> None:
    drop_vector_indexes(engine)  # type: ignore[arg-type]
    create_ivfflat_index(engine, lists=100)  # type: ignore[arg-type]


def _hnsw_8_32(engine: object) -> None:
    drop_vector_indexes(engine)  # type: ignore[arg-type]
    create_hnsw_index(engine, m=8, ef_construction=32)  # type: ignore[arg-type]


def _hnsw_16_64(engine: object) -> None:
    drop_vector_indexes(engine)  # type: ignore[arg-type]
    create_hnsw_index(engine, m=16, ef_construction=64)  # type: ignore[arg-type]


def _hnsw_32_128(engine: object) -> None:
    drop_vector_indexes(engine)  # type: ignore[arg-type]
    create_hnsw_index(engine, m=32, ef_construction=128)  # type: ignore[arg-type]


INDEX_CONFIGS = [
    IndexConfig("no index", _no_index),
    IndexConfig("ivfflat(lists=100)", _ivfflat),
    IndexConfig("hnsw(m=8, ef=32)", _hnsw_8_32),
    IndexConfig("hnsw(m=16, ef=64)", _hnsw_16_64),
    IndexConfig("hnsw(m=32, ef=128)", _hnsw_32_128),
]


def _index_size_kb(engine: object) -> float:
    sql = text("""
        SELECT pg_relation_size(indexrelid)
        FROM pg_stat_user_indexes
        WHERE relname = 'chunks' AND indexrelname IN ('ix_chunks_hnsw', 'ix_chunks_ivfflat')
        ORDER BY pg_relation_size(indexrelid) DESC
        LIMIT 1
    """)
    with engine.connect() as conn:  # type: ignore[union-attr]
        row = conn.execute(sql).fetchone()
    return round(row[0] / 1024, 1) if row else 0.0


def _exact_top10(engine: object, embedder: LocalEmbedder, queries: list[str]) -> list[list[object]]:
    """Compute exact nearest-neighbour top-10 for Recall@10 baseline."""
    results = []
    for q in queries:
        chunks = retrieve(engine, embedder, q, mode="semantic", k=10)  # type: ignore[arg-type]
        results.append([c.id for c in chunks])
    return results


def _measure(
    engine: object,
    embedder: LocalEmbedder,
    queries: list[str],
    exact_results: list[list[object]],
) -> tuple[float, float, float]:
    latencies: list[float] = []
    recall_sum = 0.0

    for q, exact in zip(queries, exact_results):
        t0 = time.perf_counter()
        chunks = retrieve(engine, embedder, q, mode="semantic", k=10)  # type: ignore[arg-type]
        latencies.append((time.perf_counter() - t0) * 1000)
        retrieved_ids = {c.id for c in chunks}
        if exact:
            recall_sum += len(retrieved_ids & set(exact)) / len(exact)

    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(0.95 * len(latencies))]
    recall = recall_sum / len(queries)
    return round(p50, 2), round(p95, 2), round(recall, 4)


def main() -> None:
    url = os.environ.get("HYBRIDRAG_DATABASE_URL")
    if not url:
        print("HYBRIDRAG_DATABASE_URL not set")
        raise SystemExit(1)

    if not any(CORPUS_DIR.glob("*.txt")):
        print(f"No corpus files found in {CORPUS_DIR}.")
        print("Run: python fixtures/corpus/fetch_corpus.py")
        raise SystemExit(1)

    embedder = LocalEmbedder()
    engine = create_engine(url)

    print("Setting up schema and ingesting corpus …")
    with engine.connect() as conn:
        conn.execute(text("DROP TABLE IF EXISTS chunks"))
        conn.commit()
    create_schema(engine, embedder.dimension)
    ids = ingest_directory(engine, embedder, CORPUS_DIR, chunk_size=200, overlap=20)
    print(f"Ingested {len(ids)} chunks.")

    print("Computing exact NN baseline …")
    exact_results = _exact_top10(engine, embedder, QUERY_SET)

    rows: list[dict[str, object]] = []

    for cfg in INDEX_CONFIGS:
        print(f"Benchmarking: {cfg.label} …")
        t_build = time.perf_counter()
        cfg.setup_fn(engine)
        build_ms = round((time.perf_counter() - t_build) * 1000, 1)
        size_kb = _index_size_kb(engine)
        p50, p95, recall = _measure(engine, embedder, QUERY_SET, exact_results)
        rows.append({
            "label": cfg.label,
            "build_ms": build_ms,
            "size_kb": size_kb,
            "p50_ms": p50,
            "p95_ms": p95,
            "recall_at_10": recall,
        })
        print(f"  p50={p50}ms p95={p95}ms recall={recall:.4f} build={build_ms}ms size={size_kb}KB")

    # Write results.md
    header = "| Index config | Build (ms) | Size (KB) | p50 (ms) | p95 (ms) | Recall@10 |"
    divider = "|---|---|---|---|---|---|"
    table_rows = [
        f"| {r['label']} | {r['build_ms']} | {r['size_kb']} | {r['p50_ms']} | {r['p95_ms']} | {r['recall_at_10']} |"
        for r in rows
    ]

    content = "\n".join([
        "# HNSW Tuning Benchmark Results",
        "",
        header,
        divider,
        *table_rows,
        "",
        "## Interpretation",
        "",
        "> _Fill in after running the benchmark. Note the p50/p95 crossover points and the_",
        "> _recall degradation (if any) for aggressive HNSW settings._",
    ])
    RESULTS_MD.write_text(content + "\n", encoding="utf-8")
    print(f"\nResults written to {RESULTS_MD}")


if __name__ == "__main__":
    main()
