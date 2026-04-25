#!/usr/bin/env python3
"""
Build a local query package over extracted facility records.

This creates a sparse TF-IDF vector index over facility_text_chunks.csv. It is
fully local and dependency-light: only numpy plus the Python standard library.
For production semantic search, replace this TF-IDF index with embeddings from
OpenAI, Databricks Vector Search, pgvector, Pinecone, etc. The metadata layout
is intentionally compatible with that migration.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_+.-]{1,}")
STOPWORDS = {
    "and",
    "are",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text or "") if token.lower() not in STOPWORDS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build local SQL + vector-query artifacts.")
    parser.add_argument(
        "--extraction-dir",
        default="outputs/facility_extraction",
        help="Directory created by extract_facility_records.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/facility_query_index",
        help="Directory for query index artifacts.",
    )
    parser.add_argument("--max-features", type=int, default=20000, help="Maximum TF-IDF vocabulary size.")
    parser.add_argument("--min-document-frequency", type=int, default=2, help="Minimum chunk document frequency.")
    return parser.parse_args()


def load_chunks(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_vocab(chunks: list[dict[str, str]], max_features: int, min_df: int) -> tuple[dict[str, int], np.ndarray]:
    df_counts: Counter[str] = Counter()
    term_counts: Counter[str] = Counter()

    for chunk in chunks:
        tokens = tokenize(chunk["chunk_text"])
        unique_tokens = set(tokens)
        df_counts.update(unique_tokens)
        term_counts.update(tokens)

    eligible = [
        token
        for token, df in df_counts.items()
        if df >= min_df and not token.isdigit()
    ]
    eligible.sort(key=lambda token: (term_counts[token], df_counts[token], token), reverse=True)
    selected = eligible[:max_features]
    vocab = {token: idx for idx, token in enumerate(selected)}

    n_docs = len(chunks)
    idf = np.ones(len(vocab), dtype=np.float32)
    for token, idx in vocab.items():
        idf[idx] = math.log((1 + n_docs) / (1 + df_counts[token])) + 1.0
    return vocab, idf


def vectorize_chunks(
    chunks: list[dict[str, str]],
    vocab: dict[str, int],
    idf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []

    for chunk in chunks:
        counts: Counter[int] = Counter()
        for token in tokenize(chunk["chunk_text"]):
            idx = vocab.get(token)
            if idx is not None:
                counts[idx] += 1

        norm = 0.0
        row_items: list[tuple[int, float]] = []
        for idx, count in counts.items():
            weight = (1.0 + math.log(count)) * float(idf[idx])
            norm += weight * weight
            row_items.append((idx, weight))

        if norm > 0:
            norm = math.sqrt(norm)
            for idx, weight in sorted(row_items):
                indices.append(idx)
                data.append(weight / norm)

        indptr.append(len(indices))

    return (
        np.array(indptr, dtype=np.int64),
        np.array(indices, dtype=np.int32),
        np.array(data, dtype=np.float32),
    )


def write_metadata(chunks: list[dict[str, str]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as fh:
        for ordinal, chunk in enumerate(chunks):
            metadata: dict[str, Any] = {
                "chunk_id": ordinal,
                "facility_id": chunk["facility_id"],
                "source_row_number": int(chunk["source_row_number"]),
                "chunk_type": chunk["chunk_type"],
                "ordinal": int(chunk["ordinal"]),
                "city": chunk["city"] or None,
                "state_or_region": chunk["state_or_region"] or None,
                "facility_type": chunk["facility_type"] or None,
                "text": chunk["chunk_text"],
            }
            fh.write(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    args = parse_args()
    extraction_dir = Path(args.extraction_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = extraction_dir / "facility_text_chunks.csv"
    sqlite_path = extraction_dir / "facilities.sqlite"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing text chunks file: {chunks_path}")
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Missing SQLite database: {sqlite_path}")

    chunks = load_chunks(chunks_path)
    vocab, idf = build_vocab(chunks, args.max_features, args.min_document_frequency)
    indptr, indices, data = vectorize_chunks(chunks, vocab, idf)

    np.savez_compressed(
        output_dir / "facility_text_tfidf_index.npz",
        indptr=indptr,
        indices=indices,
        data=data,
        idf=idf,
        n_rows=np.array([len(chunks)], dtype=np.int64),
        n_features=np.array([len(vocab)], dtype=np.int64),
    )
    (output_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    write_metadata(chunks, output_dir / "chunk_metadata.jsonl")

    manifest = {
        "index_type": "sparse_tfidf_cosine",
        "purpose": "Local vector-style retrieval over facility descriptions, procedures, equipment, capabilities, and specialties.",
        "source_extraction_dir": str(extraction_dir),
        "sqlite_database": str(sqlite_path),
        "chunks_indexed": len(chunks),
        "features": len(vocab),
        "min_document_frequency": args.min_document_frequency,
        "outputs": {
            "vector_index": "facility_text_tfidf_index.npz",
            "vocabulary": "vocab.json",
            "chunk_metadata": "chunk_metadata.jsonl",
        },
        "note": "This is a local lexical vector index. For semantic production search, use the same chunk_metadata.jsonl with embedding vectors in Databricks Vector Search, pgvector, or another vector store.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"chunks_indexed": len(chunks), "features": len(vocab)}, indent=2))
    print(f"Wrote query index artifacts to {output_dir}")


if __name__ == "__main__":
    main()
