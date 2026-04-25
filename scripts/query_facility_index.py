#!/usr/bin/env python3
"""
Query the local facility SQL + sparse vector index.

Examples:
  python3 scripts/query_facility_index.py "emergency eye care in Noida"
  python3 scripts/query_facility_index.py "CT scanner" --state Maharashtra --limit 10
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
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
    parser = argparse.ArgumentParser(description="Query local facility retrieval index.")
    parser.add_argument("query", help="Natural-language query.")
    parser.add_argument("--index-dir", default="outputs/facility_query_index", help="Index artifact directory.")
    parser.add_argument("--sqlite", default="outputs/facility_extraction/facilities.sqlite", help="SQLite database path.")
    parser.add_argument("--state", default=None, help="Optional state/region filter.")
    parser.add_argument("--city", default=None, help="Optional city filter.")
    parser.add_argument("--facility-type", default=None, help="Optional facility type filter.")
    parser.add_argument("--limit", type=int, default=10, help="Number of results.")
    return parser.parse_args()


def load_metadata(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def query_vector(query: str, vocab: dict[str, int], idf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts: Counter[int] = Counter()
    for token in tokenize(query):
        idx = vocab.get(token)
        if idx is not None:
            counts[idx] += 1

    q_indices: list[int] = []
    q_data: list[float] = []
    norm = 0.0
    for idx, count in counts.items():
        weight = (1.0 + math.log(count)) * float(idf[idx])
        norm += weight * weight
        q_indices.append(idx)
        q_data.append(weight)

    if norm == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

    norm = math.sqrt(norm)
    order = np.argsort(np.array(q_indices))
    return (
        np.array(q_indices, dtype=np.int32)[order],
        (np.array(q_data, dtype=np.float32) / norm)[order],
    )


def sparse_scores(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    q_indices: np.ndarray,
    q_data: np.ndarray,
) -> np.ndarray:
    q_weights = {int(idx): float(weight) for idx, weight in zip(q_indices, q_data)}
    scores = np.zeros(len(indptr) - 1, dtype=np.float32)

    for row_idx in range(len(indptr) - 1):
        start = int(indptr[row_idx])
        end = int(indptr[row_idx + 1])
        score = 0.0
        for idx, weight in zip(indices[start:end], data[start:end]):
            score += float(weight) * q_weights.get(int(idx), 0.0)
        scores[row_idx] = score
    return scores


def passes_filters(row: dict[str, Any], state: str | None, city: str | None, facility_type: str | None) -> bool:
    if state and (row.get("state_or_region") or "").lower() != state.lower():
        return False
    if city and (row.get("city") or "").lower() != city.lower():
        return False
    if facility_type and (row.get("facility_type") or "").lower() != facility_type.lower():
        return False
    return True


def facility_details(conn: sqlite3.Connection, facility_id: str) -> dict[str, Any]:
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        """
        SELECT facility_id, name, facility_type, operator_type, city, state_or_region,
               full_address, latitude, longitude, description
        FROM facilities
        WHERE facility_id = ?
        """,
        (facility_id,),
    ).fetchone()
    return dict(row) if row else {"facility_id": facility_id}


def main() -> None:
    args = parse_args()
    index_dir = Path(args.index_dir)
    index = np.load(index_dir / "facility_text_tfidf_index.npz")
    vocab = json.loads((index_dir / "vocab.json").read_text(encoding="utf-8"))
    metadata = load_metadata(index_dir / "chunk_metadata.jsonl")

    q_indices, q_data = query_vector(args.query, vocab, index["idf"])
    if len(q_indices) == 0:
        print(json.dumps({"query": args.query, "results": [], "message": "No query terms were in the index vocabulary."}))
        return

    scores = sparse_scores(index["indptr"], index["indices"], index["data"], q_indices, q_data)
    ranked = np.argsort(-scores)

    seen_facilities: set[str] = set()
    results: list[dict[str, Any]] = []
    conn = sqlite3.connect(args.sqlite)
    try:
        for chunk_id in ranked:
            score = float(scores[chunk_id])
            if score <= 0:
                break
            chunk = metadata[int(chunk_id)]
            if not passes_filters(chunk, args.state, args.city, args.facility_type):
                continue
            facility_id = chunk["facility_id"]
            if facility_id in seen_facilities:
                continue
            seen_facilities.add(facility_id)
            details = facility_details(conn, facility_id)
            results.append(
                {
                    "score": round(score, 6),
                    "matched_chunk_type": chunk["chunk_type"],
                    "matched_text": chunk["text"],
                    "facility": details,
                }
            )
            if len(results) >= args.limit:
                break
    finally:
        conn.close()

    print(json.dumps({"query": args.query, "results": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
