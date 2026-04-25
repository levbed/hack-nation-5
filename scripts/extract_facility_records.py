#!/usr/bin/env python3
"""
Lossless extraction pipeline for the Indian facility workbook.

Outputs:
  - facilities.jsonl: one typed, nested record per source row
  - facilities_core.csv: one scalar row per facility
  - facility_contacts.csv: phones, email, websites, social links
  - facility_items.csv: specialties, procedures, equipment, capabilities, affiliations
  - facility_text_chunks.csv: text chunks suitable for embeddings/RAG
  - facilities.sqlite: queryable SQLite copy with FTS when available
  - manifest.json: source schema, counts, and validation summary

The extractor preserves every source cell in each JSONL record under raw_fields.
Parsed fields are additive; if a cell cannot be parsed cleanly, the original value
still remains in raw_fields and the parse issue is recorded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import sqlite3
from collections import Counter
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from openpyxl import load_workbook


LIST_FIELDS = {
    "phone_numbers",
    "websites",
    "affiliationTypeIds",
    "specialties",
    "procedure",
    "equipment",
    "capability",
}

NULL_STRING_MARKERS = {"null", "none", "nan", "nat", "n/a", "na"}

INTEGER_FIELDS = {
    "officialPhone",
    "yearEstablished",
    "numberDoctors",
    "capacity",
    "distinct_social_media_presence_count",
    "affiliated_staff_presence",
    "custom_logo_presence",
    "number_of_facts_about_the_organization",
    "post_metrics_post_count",
    "engagement_metrics_n_followers",
    "engagement_metrics_n_likes",
    "engagement_metrics_n_engagements",
}

FLOAT_FIELDS = {"latitude", "longitude"}

DATE_FIELDS = {
    "recency_of_page_update",
    "post_metrics_most_recent_social_media_post_date",
}

CONTACT_LINK_FIELDS = {
    "officialWebsite": "official_website",
    "facebookLink": "facebook",
    "twitterLink": "twitter",
    "linkedinLink": "linkedin",
    "instagramLink": "instagram",
}

SCALAR_CORE_EXCLUDE = LIST_FIELDS | {
    "description",
    "phone_numbers",
    "websites",
    "officialWebsite",
    "facebookLink",
    "twitterLink",
    "linkedinLink",
    "instagramLink",
}


def stable_facility_id(row_number: int, raw_fields: dict[str, Any]) -> str:
    identity = {
        "source_row_number": row_number,
        "name": raw_fields.get("name"),
        "address_line1": raw_fields.get("address_line1"),
        "address_city": raw_fields.get("address_city"),
        "address_stateOrRegion": raw_fields.get("address_stateOrRegion"),
        "latitude": raw_fields.get("latitude"),
        "longitude": raw_fields.get("longitude"),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return f"fac_{digest[:16]}"


def is_blank(value: Any) -> bool:
    return (
        value is None
        or (isinstance(value, float) and math.isnan(value))
        or (isinstance(value, str) and value.strip().lower() in NULL_STRING_MARKERS | {""})
    )


def json_safe(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def parse_json_list(value: Any, field: str, issues: list[dict[str, str]]) -> list[Any]:
    if is_blank(value):
        return []
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return [json_safe(value)]

    text = value.strip()
    if text == "":
        return []

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        issues.append({"field": field, "issue": "json_value_was_not_list"})
        return [parsed]
    except json.JSONDecodeError:
        # Keep extraction going for hand-entered list cells while retaining the raw value.
        issues.append({"field": field, "issue": "list_json_parse_failed"})
        return [text]


def coerce_integer(value: Any, field: str, issues: list[dict[str, str]]) -> int | None:
    if is_blank(value):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        issues.append({"field": field, "issue": "integer_field_had_fractional_value"})
        return int(value)
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        return int(float(text))
    issues.append({"field": field, "issue": "integer_parse_failed"})
    return None


def coerce_float(value: Any, field: str, issues: list[dict[str, str]]) -> float | None:
    if is_blank(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        issues.append({"field": field, "issue": "float_parse_failed"})
        return None


def coerce_date(value: Any, field: str, issues: list[dict[str, str]]) -> str | None:
    if is_blank(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.date().isoformat() if isinstance(value, datetime) else value.isoformat()
    text = str(value).strip()
    try:
        return datetime.fromisoformat(text).date().isoformat()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    issues.append({"field": field, "issue": "date_parse_failed"})
    return text


def normalize_url(value: Any) -> str | None:
    if is_blank(value):
        return None
    text = str(value).strip()
    if text == "":
        return None
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        return text
    if "." in text and " " not in text:
        return f"https://{text}"
    return text


def extract_domain(url: str | None) -> str | None:
    if not url:
        return None
    match = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://([^/]+)", url)
    host = match.group(1) if match else url.split("/")[0]
    return host.lower().removeprefix("www.")


def build_address(raw: dict[str, Any]) -> dict[str, Any]:
    lines = [
        raw.get("address_line1"),
        raw.get("address_line2"),
        raw.get("address_line3"),
        raw.get("address_city"),
        raw.get("address_stateOrRegion"),
        raw.get("address_zipOrPostcode"),
        raw.get("address_country"),
    ]
    full_address = ", ".join(str(x).strip() for x in lines if not is_blank(x))
    return {
        "line1": raw.get("address_line1"),
        "line2": raw.get("address_line2"),
        "line3": raw.get("address_line3"),
        "city": raw.get("address_city"),
        "state_or_region": raw.get("address_stateOrRegion"),
        "zip_or_postcode": raw.get("address_zipOrPostcode"),
        "country": raw.get("address_country"),
        "country_code": raw.get("address_countryCode"),
        "full_address": full_address,
    }


def build_record(row_number: int, headers: list[str], values: Iterable[Any]) -> dict[str, Any]:
    raw_fields = {header: json_safe(value) for header, value in zip(headers, values)}
    issues: list[dict[str, str]] = []
    typed: dict[str, Any] = {}

    for field, value in raw_fields.items():
        if field in LIST_FIELDS:
            typed[field] = parse_json_list(value, field, issues)
        elif field in INTEGER_FIELDS:
            typed[field] = coerce_integer(value, field, issues)
        elif field in FLOAT_FIELDS:
            typed[field] = coerce_float(value, field, issues)
        elif field in DATE_FIELDS:
            typed[field] = coerce_date(value, field, issues)
        else:
            typed[field] = None if is_blank(value) else value

    facility_id = stable_facility_id(row_number, raw_fields)
    websites = [normalize_url(url) for url in typed.get("websites", [])]
    websites = [url for url in websites if url]

    record = {
        "facility_id": facility_id,
        "source": {
            "row_number": row_number,
            "sheet_row_number": row_number + 1,
        },
        "name": typed.get("name"),
        "facility_type": typed.get("facilityTypeId"),
        "operator_type": typed.get("operatorTypeId"),
        "address": build_address(raw_fields),
        "geo": {
            "latitude": typed.get("latitude"),
            "longitude": typed.get("longitude"),
        },
        "contacts": {
            "phone_numbers": [str(x) for x in typed.get("phone_numbers", []) if not is_blank(x)],
            "official_phone": str(typed["officialPhone"]) if typed.get("officialPhone") is not None else None,
            "email": typed.get("email"),
            "websites": websites,
            "official_website": normalize_url(typed.get("officialWebsite")),
            "social_links": {
                "facebook": normalize_url(typed.get("facebookLink")),
                "twitter": normalize_url(typed.get("twitterLink")),
                "linkedin": normalize_url(typed.get("linkedinLink")),
                "instagram": normalize_url(typed.get("instagramLink")),
            },
        },
        "clinical_profile": {
            "specialties": typed.get("specialties", []),
            "procedures": typed.get("procedure", []),
            "equipment": typed.get("equipment", []),
            "capabilities": typed.get("capability", []),
            "description": typed.get("description"),
            "number_doctors": typed.get("numberDoctors"),
            "capacity": typed.get("capacity"),
        },
        "organization": {
            "year_established": typed.get("yearEstablished"),
            "affiliation_type_ids": typed.get("affiliationTypeIds", []),
            "affiliated_staff_presence": typed.get("affiliated_staff_presence"),
            "custom_logo_presence": typed.get("custom_logo_presence"),
            "number_of_facts_about_the_organization": typed.get("number_of_facts_about_the_organization"),
        },
        "digital_presence": {
            "recency_of_page_update": typed.get("recency_of_page_update"),
            "distinct_social_media_presence_count": typed.get("distinct_social_media_presence_count"),
            "post_metrics_most_recent_social_media_post_date": typed.get(
                "post_metrics_most_recent_social_media_post_date"
            ),
            "post_metrics_post_count": typed.get("post_metrics_post_count"),
            "engagement_metrics_n_followers": typed.get("engagement_metrics_n_followers"),
            "engagement_metrics_n_likes": typed.get("engagement_metrics_n_likes"),
            "engagement_metrics_n_engagements": typed.get("engagement_metrics_n_engagements"),
        },
        "typed_fields": typed,
        "raw_fields": raw_fields,
        "parse_issues": issues,
    }
    return record


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def as_csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def flatten_core(record: dict[str, Any], headers: list[str]) -> dict[str, Any]:
    raw = record["raw_fields"]
    typed = record["typed_fields"]
    row: dict[str, Any] = {
        "facility_id": record["facility_id"],
        "source_row_number": record["source"]["row_number"],
        "sheet_row_number": record["source"]["sheet_row_number"],
        "name": record["name"],
        "full_address": record["address"]["full_address"],
        "latitude": record["geo"]["latitude"],
        "longitude": record["geo"]["longitude"],
    }
    for header in headers:
        if header not in SCALAR_CORE_EXCLUDE:
            row[header] = as_csv_value(typed.get(header, raw.get(header)))
    row["raw_fields_json"] = json.dumps(raw, ensure_ascii=False, sort_keys=True)
    row["parse_issues_json"] = json.dumps(record["parse_issues"], ensure_ascii=False)
    return row


def contact_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    contacts = record["contacts"]

    for ordinal, phone in enumerate(contacts["phone_numbers"], start=1):
        rows.append(contact_row(record, "phone", phone, ordinal))
    if contacts["official_phone"]:
        rows.append(contact_row(record, "official_phone", contacts["official_phone"], 1))
    if contacts["email"]:
        rows.append(contact_row(record, "email", contacts["email"], 1))

    for ordinal, url in enumerate(contacts["websites"], start=1):
        rows.append(contact_row(record, "website", url, ordinal, extract_domain(url)))
    if contacts["official_website"]:
        url = contacts["official_website"]
        rows.append(contact_row(record, "official_website", url, 1, extract_domain(url)))

    for platform, url in contacts["social_links"].items():
        if url:
            rows.append(contact_row(record, platform, url, 1, extract_domain(url)))
    return rows


def contact_row(
    record: dict[str, Any],
    contact_type: str,
    value: str,
    ordinal: int,
    domain: str | None = None,
) -> dict[str, Any]:
    return {
        "facility_id": record["facility_id"],
        "source_row_number": record["source"]["row_number"],
        "contact_type": contact_type,
        "contact_value": value,
        "domain": domain,
        "ordinal": ordinal,
    }


def item_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    profile = record["clinical_profile"]
    org = record["organization"]
    groups = {
        "specialty": profile["specialties"],
        "procedure": profile["procedures"],
        "equipment": profile["equipment"],
        "capability": profile["capabilities"],
        "affiliation_type_id": org["affiliation_type_ids"],
    }

    rows: list[dict[str, Any]] = []
    for item_type, values in groups.items():
        for ordinal, value in enumerate(values or [], start=1):
            rows.append(
                {
                    "facility_id": record["facility_id"],
                    "source_row_number": record["source"]["row_number"],
                    "item_type": item_type,
                    "item_value": json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value,
                    "ordinal": ordinal,
                }
            )
    return rows


def text_chunk_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    description = record["clinical_profile"].get("description")
    if description:
        rows.append(text_chunk_row(record, "description", description, 1))

    groups = {
        "procedure": record["clinical_profile"]["procedures"],
        "equipment": record["clinical_profile"]["equipment"],
        "capability": record["clinical_profile"]["capabilities"],
        "specialty": record["clinical_profile"]["specialties"],
    }
    for chunk_type, values in groups.items():
        for ordinal, value in enumerate(values or [], start=1):
            if not is_blank(value):
                rows.append(text_chunk_row(record, chunk_type, str(value), ordinal))
    return rows


def text_chunk_row(record: dict[str, Any], chunk_type: str, text: str, ordinal: int) -> dict[str, Any]:
    return {
        "facility_id": record["facility_id"],
        "source_row_number": record["source"]["row_number"],
        "chunk_type": chunk_type,
        "chunk_text": text,
        "ordinal": ordinal,
        "city": record["address"]["city"],
        "state_or_region": record["address"]["state_or_region"],
        "facility_type": record["facility_type"],
    }


def write_sqlite(
    path: Path,
    core_rows: list[dict[str, Any]],
    contacts: list[dict[str, Any]],
    items: list[dict[str, Any]],
    text_chunks: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> bool:
    for sqlite_path in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        if sqlite_path.exists():
            sqlite_path.unlink()

    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            """
            CREATE TABLE facilities (
              facility_id TEXT PRIMARY KEY,
              source_row_number INTEGER NOT NULL,
              name TEXT,
              facility_type TEXT,
              operator_type TEXT,
              city TEXT,
              state_or_region TEXT,
              zip_or_postcode TEXT,
              country TEXT,
              full_address TEXT,
              latitude REAL,
              longitude REAL,
              description TEXT,
              number_doctors INTEGER,
              capacity INTEGER,
              raw_fields_json TEXT NOT NULL,
              record_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE facility_contacts (
              facility_id TEXT NOT NULL,
              source_row_number INTEGER NOT NULL,
              contact_type TEXT NOT NULL,
              contact_value TEXT,
              domain TEXT,
              ordinal INTEGER,
              FOREIGN KEY(facility_id) REFERENCES facilities(facility_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE facility_items (
              facility_id TEXT NOT NULL,
              source_row_number INTEGER NOT NULL,
              item_type TEXT NOT NULL,
              item_value TEXT,
              ordinal INTEGER,
              FOREIGN KEY(facility_id) REFERENCES facilities(facility_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE facility_text_chunks (
              facility_id TEXT NOT NULL,
              source_row_number INTEGER NOT NULL,
              chunk_type TEXT NOT NULL,
              chunk_text TEXT NOT NULL,
              ordinal INTEGER,
              city TEXT,
              state_or_region TEXT,
              facility_type TEXT,
              FOREIGN KEY(facility_id) REFERENCES facilities(facility_id)
            )
            """
        )

        conn.executemany(
            """
            INSERT INTO facilities VALUES (
              :facility_id, :source_row_number, :name, :facility_type, :operator_type,
              :city, :state_or_region, :zip_or_postcode, :country, :full_address,
              :latitude, :longitude, :description, :number_doctors, :capacity,
              :raw_fields_json, :record_json
            )
            """,
            [
                {
                    "facility_id": record["facility_id"],
                    "source_row_number": record["source"]["row_number"],
                    "name": record["name"],
                    "facility_type": record["facility_type"],
                    "operator_type": record["operator_type"],
                    "city": record["address"]["city"],
                    "state_or_region": record["address"]["state_or_region"],
                    "zip_or_postcode": record["address"]["zip_or_postcode"],
                    "country": record["address"]["country"],
                    "full_address": record["address"]["full_address"],
                    "latitude": record["geo"]["latitude"],
                    "longitude": record["geo"]["longitude"],
                    "description": record["clinical_profile"]["description"],
                    "number_doctors": record["clinical_profile"]["number_doctors"],
                    "capacity": record["clinical_profile"]["capacity"],
                    "raw_fields_json": json.dumps(record["raw_fields"], ensure_ascii=False, sort_keys=True),
                    "record_json": json.dumps(record, ensure_ascii=False, sort_keys=True),
                }
                for record in records
            ],
        )
        conn.executemany(
            "INSERT INTO facility_contacts VALUES (:facility_id,:source_row_number,:contact_type,:contact_value,:domain,:ordinal)",
            contacts,
        )
        conn.executemany(
            "INSERT INTO facility_items VALUES (:facility_id,:source_row_number,:item_type,:item_value,:ordinal)",
            items,
        )
        conn.executemany(
            """
            INSERT INTO facility_text_chunks VALUES (
              :facility_id,:source_row_number,:chunk_type,:chunk_text,:ordinal,
              :city,:state_or_region,:facility_type
            )
            """,
            text_chunks,
        )

        conn.execute("CREATE INDEX idx_facilities_location ON facilities(state_or_region, city)")
        conn.execute("CREATE INDEX idx_facilities_type ON facilities(facility_type, operator_type)")
        conn.execute("CREATE INDEX idx_items_type_value ON facility_items(item_type, item_value)")
        conn.execute("CREATE INDEX idx_contacts_type ON facility_contacts(contact_type)")

        fts_created = False
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE facility_text_fts USING fts5(
                  facility_id UNINDEXED,
                  chunk_type UNINDEXED,
                  chunk_text,
                  city UNINDEXED,
                  state_or_region UNINDEXED,
                  facility_type UNINDEXED
                )
                """
            )
            conn.execute(
                """
                INSERT INTO facility_text_fts
                SELECT facility_id, chunk_type, chunk_text, city, state_or_region, facility_type
                FROM facility_text_chunks
                """
            )
            fts_created = True
        except sqlite3.OperationalError:
            fts_created = False

        conn.commit()
        return fts_created
    finally:
        conn.close()


def summarize_schema(headers: list[str], records: list[dict[str, Any]]) -> dict[str, Any]:
    non_null_counts: Counter[str] = Counter()
    type_counts: dict[str, Counter[str]] = {header: Counter() for header in headers}

    for record in records:
        for header, value in record["raw_fields"].items():
            if value is not None:
                non_null_counts[header] += 1
                type_counts[header][type(value).__name__] += 1

    return {
        header: {
            "non_null_count": non_null_counts[header],
            "null_count": len(records) - non_null_counts[header],
            "source_python_types": dict(type_counts[header]),
            "parsed_as": (
                "list"
                if header in LIST_FIELDS
                else "integer"
                if header in INTEGER_FIELDS
                else "float"
                if header in FLOAT_FIELDS
                else "date"
                if header in DATE_FIELDS
                else "string_or_source_scalar"
            ),
        }
        for header in headers
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Indian facility records into query-friendly files.")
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
        "--output-dir",
        default="outputs/facility_extraction",
        help="Directory for extracted artifacts.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validate_facility_extraction.py after extraction completes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    workbook = load_workbook(input_path, read_only=True, data_only=True)
    sheet = workbook[args.sheet] if args.sheet else workbook.active
    rows = sheet.iter_rows(values_only=True)
    headers = [str(value).strip() for value in next(rows)]

    records = [build_record(index, headers, row) for index, row in enumerate(rows, start=1)]
    core_rows = [flatten_core(record, headers) for record in records]
    contacts = [row for record in records for row in contact_rows(record)]
    items = [row for record in records for row in item_rows(record)]
    text_chunks = [row for record in records for row in text_chunk_rows(record)]

    write_jsonl(output_dir / "facilities.jsonl", records)

    core_fields = list(core_rows[0].keys()) if core_rows else []
    write_csv(output_dir / "facilities_core.csv", core_rows, core_fields)
    write_csv(
        output_dir / "facility_contacts.csv",
        contacts,
        ["facility_id", "source_row_number", "contact_type", "contact_value", "domain", "ordinal"],
    )
    write_csv(
        output_dir / "facility_items.csv",
        items,
        ["facility_id", "source_row_number", "item_type", "item_value", "ordinal"],
    )
    write_csv(
        output_dir / "facility_text_chunks.csv",
        text_chunks,
        [
            "facility_id",
            "source_row_number",
            "chunk_type",
            "chunk_text",
            "ordinal",
            "city",
            "state_or_region",
            "facility_type",
        ],
    )
    sqlite_fts_created = write_sqlite(
        output_dir / "facilities.sqlite",
        core_rows,
        contacts,
        items,
        text_chunks,
        records,
    )

    parse_issue_counts = Counter(
        f"{issue['field']}:{issue['issue']}" for record in records for issue in record["parse_issues"]
    )
    manifest = {
        "input_file": str(input_path),
        "sheet": sheet.title,
        "source_rows": len(records),
        "source_columns": len(headers),
        "headers": headers,
        "outputs": {
            "facilities_jsonl": "facilities.jsonl",
            "facilities_core_csv": "facilities_core.csv",
            "facility_contacts_csv": "facility_contacts.csv",
            "facility_items_csv": "facility_items.csv",
            "facility_text_chunks_csv": "facility_text_chunks.csv",
            "sqlite": "facilities.sqlite",
        },
        "row_counts": {
            "facilities": len(records),
            "facility_contacts": len(contacts),
            "facility_items": len(items),
            "facility_text_chunks": len(text_chunks),
        },
        "schema": summarize_schema(headers, records),
        "parse_issue_counts": dict(parse_issue_counts),
        "sqlite_fts_created": sqlite_fts_created,
        "lossless_policy": "Every source cell is preserved in facilities.jsonl raw_fields and SQLite facilities.raw_fields_json.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(manifest["row_counts"], indent=2))
    print(f"Wrote extraction artifacts to {output_dir}")

    if args.validate:
        validator = Path(__file__).with_name("validate_facility_extraction.py")
        command = [
            sys.executable,
            str(validator),
            "--input",
            str(input_path),
            "--extraction-dir",
            str(output_dir),
        ]
        if args.sheet:
            command.extend(["--sheet", args.sheet])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
