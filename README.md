# mem-hybrid-rag

**Study 2** in a portfolio series building toward [`huginn`](../mem_overview/docs/portfolio-prd.md) — a single-user agent memory system.

Extends Study 1 ([`mem-rag-foundation`](https://github.com/jfdasher/mem-rag-foundation)) into **hybrid retrieval**: BM25 via Postgres `tsvector`, RRF fusion, recursive file ingestion with word-windowed chunking, and a benchmarked HNSW index-tuning harness.

**Resume bullet**: *"Hybrid (semantic + BM25) retrieval with RRF over Postgres `pgvector`/`tsvector`, with published HNSW tuning benchmarks and recursive multi-format ingestion."*

---

## Setup

```bash
uv sync --extra dev

# Start local Postgres (pgvector/pgvector:pg16, port 5433)
bash scripts/dev-pg.sh
export HYBRIDRAG_DATABASE_URL=postgresql://hybridrag:hybridrag@localhost:5433/hybridrag
```

## CLI

```bash
# Ingest a single string
hybridrag ingest "The quick brown fox" --tag literature

# Ingest a directory of .md / .txt / .pdf files (chunked, recursive by default)
hybridrag ingest-dir /path/to/docs --chunk-size 512 --overlap 64 --tag project

# Query — choose a retrieval mode
hybridrag query "quick fox" --mode hybrid --k 5
hybridrag query "quick fox" --mode semantic --k 5
hybridrag query "quick fox" --mode bm25 --k 5
```

Set `HYBRIDRAG_EMBEDDER=openai` and `OPENAI_API_KEY=...` to use the OpenAI embedder.

---

## When to use each retrieval mode

| Mode | Best for | Example query |
|---|---|---|
| `semantic` | Paraphrase / conceptual queries | `"animal companion for humans"` matches *Dogs are man's best friend* |
| `bm25` | Exact keywords, rare terms, proper nouns | `"zygomorphic"` reliably finds the document containing that word |
| `hybrid` | General use — combines both via RRF | Default; handles paraphrase *and* keyword queries gracefully |

**Rule of thumb**: use `hybrid` unless you know your queries are purely keyword-based (use `bm25`) or purely conceptual (use `semantic`).

---

## Fusion: Reciprocal Rank Fusion (RRF)

Hybrid mode fuses the semantic and BM25 ranked lists using RRF with k=60:

```
score(doc) = Σ_retriever  1 / (60 + rank_retriever(doc))
```

Documents appearing in both lists receive combined scores and are boosted to the top. Documents absent from a retriever contribute 0 from that retriever.

---

## File ingestion

`ingest-dir` walks a directory, parses `.md`, `.txt`, and `.pdf` files, splits each into overlapping word-windows, and ingests each chunk. Each chunk stores:

- `document_id`: relative path of the source file
- `metadata.source_path`: absolute path

Encrypted PDFs raise a clear error. Image-only PDFs emit a warning and return empty text.

---

## HNSW benchmark

```bash
# 1. Fetch corpus (~10k chunks of public-domain text)
python fixtures/corpus/fetch_corpus.py

# 2. Run benchmark (requires HYBRIDRAG_DATABASE_URL)
python bench/hnsw_tuning.py
```

Results are written to `bench/results.md`. See that file for the interpretation paragraph.

---

## Tests

```bash
uv run pytest -n auto --timeout=120
```

Test modules are intentionally ordered as executable documentation:

1. `test_ingest.py` — ingestion contract
2. `test_retrieve.py` — nearest-neighbour semantics
3. `test_filters.py` — filter semantics (doc_id, tags, time range)
4. `test_providers.py` — embedder parity
5. `test_bm25.py` — BM25 behaviour
6. `test_fusion.py` — pure RRF function
7. `test_hybrid.py` — hybrid retrieval
8. `test_file_ingest.py` — file ingestion
9. `test_pdf.py` — PDF parser

---

## Project context

Part of a five-artifact portfolio series:
`mem-rag-foundation` → **`mem-hybrid-rag`** → `mem-graph` → MCP probe → `huginn`
