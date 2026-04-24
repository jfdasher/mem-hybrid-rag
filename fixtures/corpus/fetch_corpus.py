#!/usr/bin/env python3
"""Download ~5 public-domain books from Project Gutenberg and split into chunks.

Writes plain-text shard files to the same directory as this script.
Run once before using bench/hnsw_tuning.py.

Usage:
    python fixtures/corpus/fetch_corpus.py
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

# Project Gutenberg plain-text URLs (UTF-8 editions)
BOOKS = [
    ("pride_and_prejudice", "https://www.gutenberg.org/files/1342/1342-0.txt"),
    ("moby_dick", "https://www.gutenberg.org/files/2701/2701-0.txt"),
    ("war_and_peace", "https://www.gutenberg.org/files/2600/2600-0.txt"),
    ("adventures_of_sherlock_holmes", "https://www.gutenberg.org/files/1661/1661-0.txt"),
    ("frankenstein", "https://www.gutenberg.org/files/84/84-0.txt"),
]

CHUNK_WORDS = 200
OUTPUT_DIR = Path(__file__).parent


def word_chunks(text: str, chunk_size: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]


def fetch_and_shard(slug: str, url: str) -> int:
    print(f"Fetching {slug} …", flush=True)
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310
        raw = resp.read().decode("utf-8", errors="replace")

    chunks = word_chunks(raw, CHUNK_WORDS)
    out_file = OUTPUT_DIR / f"{slug}.txt"
    out_file.write_text("\n\n".join(chunks), encoding="utf-8")
    print(f"  → {len(chunks)} chunks written to {out_file.name}")
    return len(chunks)


def main() -> None:
    total = 0
    for slug, url in BOOKS:
        total += fetch_and_shard(slug, url)
    print(f"\nTotal chunks: {total}")


if __name__ == "__main__":
    main()
