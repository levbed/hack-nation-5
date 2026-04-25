#!/usr/bin/env python3
"""
Validate that facility extraction preserved the workbook source data.

The validation compares the Excel source rows against facilities.jsonl raw_fields
row by row. It checks:
  - source row count equals extracted record count
  - source headers equal raw_fields keys
  - each original cell value matches the extracted raw_fields value after the
    same JSON-safe serialization used by the extractor
  - per-row SHA-256 hashes match
  - SQLite facility count matches source row count, when the DB exists

On success this writes validation_report.json and exits 0. On failure it writes
the report and exits 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


def json_safe(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(row).encode("utf-8")).hexdigest()


def load_extracted_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
    return records


def compare_values(source_value: Any, extracted_value: Any) -> bool:
    return canonical_json(source_value) == canonical_json(extracted_value)


def validate_sqlite_count(sqlite_path: Path, expected_rows: int) -> dict[str, Any]:
    if not sqlite_path.exists():
        return {
            "checked": False,
            "status": "skipped",
            "reason": f"SQLite file not found: {sqlite_path}",
        }

    conn = sqlite3.connect(sqlite_path)
    try:
        count = conn.execute("SELECT count(*) FROM facilities").fetchone()[0]
    finally:
        conn.close()

    return {
        "checked": True,
        "status": "passed" if count == expected_rows else "failed",
        "expected_facilities": expected_rows,
        "actual_facilities": count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate lossless facility extraction.")
    parser.add_argument(
        "--input",
        default="VF_Hackathon_Dataset_India_Large.xlsx",
        help="Input workbook path.",
    )
    parser.add_argument(
        "--sheet",
        default=None,
        help="Sheet name. Defaults to the workbook's active sheet.",
    )
    parser.add_argument(
        "--extraction-dir",
        default="outputs/facility_extraction",
        help="Directory created by extract_facility_records.py.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=20,
        help="Maximum mismatch examples to include in the report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    extraction_dir = Path(args.extraction_dir)
    jsonl_path = extraction_dir / "facilities.jsonl"
    report_path = extraction_dir / "validation_report.json"

    workbook = load_workbook(input_path, read_only=True, data_only=True)
    sheet = workbook[args.sheet] if args.sheet else workbook.active
    source_rows_iter = sheet.iter_rows(values_only=True)
    headers = [str(value).strip() for value in next(source_rows_iter)]
    extracted_records = load_extracted_records(jsonl_path)

    source_row_count = 0
    mismatches: list[dict[str, Any]] = []
    mismatch_counts_by_column: Counter[str] = Counter()
    hash_mismatch_count = 0
    missing_raw_field_count = 0
    extra_raw_field_count = 0
    source_hashes: list[str] = []
    extracted_hashes: list[str] = []

    for source_row_number, values in enumerate(source_rows_iter, start=1):
        source_row_count += 1
        source_raw = {header: json_safe(value) for header, value in zip(headers, values)}
        source_hash = row_hash(source_raw)
        source_hashes.append(source_hash)

        if source_row_number > len(extracted_records):
            if len(mismatches) < args.max_examples:
                mismatches.append(
                    {
                        "source_row_number": source_row_number,
                        "issue": "missing_extracted_record",
                    }
                )
            continue

        record = extracted_records[source_row_number - 1]
        extracted_raw = record.get("raw_fields", {})
        extracted_hash = row_hash(extracted_raw)
        extracted_hashes.append(extracted_hash)
        if source_hash != extracted_hash:
            hash_mismatch_count += 1

        missing_fields = [header for header in headers if header not in extracted_raw]
        extra_fields = [field for field in extracted_raw if field not in headers]
        missing_raw_field_count += len(missing_fields)
        extra_raw_field_count += len(extra_fields)

        if missing_fields and len(mismatches) < args.max_examples:
            mismatches.append(
                {
                    "source_row_number": source_row_number,
                    "issue": "missing_raw_fields",
                    "fields": missing_fields,
                }
            )
        if extra_fields and len(mismatches) < args.max_examples:
            mismatches.append(
                {
                    "source_row_number": source_row_number,
                    "issue": "extra_raw_fields",
                    "fields": extra_fields,
                }
            )

        for column in headers:
            source_value = source_raw.get(column)
            extracted_value = extracted_raw.get(column)
            if not compare_values(source_value, extracted_value):
                mismatch_counts_by_column[column] += 1
                if len(mismatches) < args.max_examples:
                    mismatches.append(
                        {
                            "source_row_number": source_row_number,
                            "sheet_row_number": source_row_number + 1,
                            "column": column,
                            "source_value": source_value,
                            "extracted_value": extracted_value,
                        }
                    )

    extra_extracted_records = max(0, len(extracted_records) - source_row_count)
    source_dataset_hash = hashlib.sha256("".join(source_hashes).encode("utf-8")).hexdigest()
    extracted_dataset_hash = hashlib.sha256("".join(extracted_hashes).encode("utf-8")).hexdigest()
    sqlite_validation = validate_sqlite_count(extraction_dir / "facilities.sqlite", source_row_count)

    passed = (
        source_row_count == len(extracted_records)
        and extra_extracted_records == 0
        and hash_mismatch_count == 0
        and missing_raw_field_count == 0
        and extra_raw_field_count == 0
        and source_dataset_hash == extracted_dataset_hash
        and sqlite_validation["status"] in {"passed", "skipped"}
    )

    report = {
        "status": "passed" if passed else "failed",
        "input_file": str(input_path),
        "sheet": sheet.title,
        "extraction_dir": str(extraction_dir),
        "source_row_count": source_row_count,
        "extracted_record_count": len(extracted_records),
        "source_column_count": len(headers),
        "headers": headers,
        "raw_field_validation": {
            "row_hash_mismatch_count": hash_mismatch_count,
            "missing_raw_field_count": missing_raw_field_count,
            "extra_raw_field_count": extra_raw_field_count,
            "extra_extracted_record_count": extra_extracted_records,
            "mismatch_counts_by_column": dict(mismatch_counts_by_column),
            "examples": mismatches,
        },
        "dataset_hashes": {
            "source_raw_fields_sha256": source_dataset_hash,
            "extracted_raw_fields_sha256": extracted_dataset_hash,
            "match": source_dataset_hash == extracted_dataset_hash,
        },
        "sqlite_validation": sqlite_validation,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: report[k] for k in ("status", "source_row_count", "extracted_record_count")}, indent=2))
    print(f"Wrote validation report to {report_path}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
