# Indian Facility Data Extraction

This repository contains a local extraction and validation pipeline for the
Indian facility workbook. The scripts convert free-form facility records into
lossless JSONL, normalized relational tables, a local SQLite database, and a
query index that can be used before moving the data into Databricks.

## Local Pipeline

Run extraction and validation:

```bash
python3 scripts/extract_facility_records.py \
  --input VF_Hackathon_Dataset_India_Large.xlsx \
  --output-dir outputs/facility_extraction \
  --validate
```

Validate an existing extraction:

```bash
python3 scripts/validate_facility_extraction.py \
  --input VF_Hackathon_Dataset_India_Large.xlsx \
  --extraction-dir outputs/facility_extraction
```

Build a local retrieval index:

```bash
python3 scripts/build_facility_query_index.py \
  --extraction-dir outputs/facility_extraction \
  --output-dir outputs/facility_query_index
```

Query the local retrieval index:

```bash
python3 scripts/query_facility_index.py "CT scanner" --state Maharashtra --limit 5
```

## Outputs

The extraction creates:

- `facilities.jsonl`: canonical lossless records with `raw_fields` and typed nested fields.
- `facilities.sqlite`: local SQL database with normalized tables and full-text search.
- `facilities_core.csv`: one row per facility.
- `facility_contacts.csv`: phone, email, website, and social links.
- `facility_items.csv`: specialties, procedures, equipment, capabilities, and affiliations.
- `facility_text_chunks.csv`: text chunks for retrieval, embeddings, or vector search.
- `manifest.json`: schema, row counts, and parse validation summary.
- `validation_report.json`: row-by-row source-vs-extraction validation report.

Generated data files are ignored by git. Store them in object storage, DBFS,
or a Unity Catalog volume before loading them into Databricks.

## Databricks Handoff

After running the local extraction, upload the generated extraction directory to
Databricks-accessible storage, for example:

```text
/Volumes/<catalog>/<schema>/<volume>/facility_extraction
```

Then run:

```python
%run /Workspace/path/to/scripts/databricks_ingest_facilities
```

or execute the script as a Databricks job with:

```text
--source-path /Volumes/<catalog>/<schema>/<volume>/facility_extraction
--catalog <catalog>
--schema <schema>
--mode overwrite
```

The Databricks ingestion creates Delta tables for:

- `facilities_bronze_json`
- `facilities_core`
- `facility_contacts`
- `facility_items`
- `facility_text_chunks`

Use `facility_text_chunks` as the source table for Databricks Vector Search or
embedding workflows.
