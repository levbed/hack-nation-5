# Databricks notebook/source script
# Creates Delta tables from the local extraction artifacts after they are
# uploaded to DBFS, cloud object storage, or a Unity Catalog volume.

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import MapType, StringType


TABLES = {
    "facilities_core": "facilities_core.csv",
    "facility_contacts": "facility_contacts.csv",
    "facility_items": "facility_items.csv",
    "facility_text_chunks": "facility_text_chunks.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load facility extraction artifacts into Databricks Delta tables.")
    parser.add_argument(
        "--source-path",
        required=True,
        help="Directory containing facilities.jsonl and normalized CSV files.",
    )
    parser.add_argument("--catalog", default=None, help="Optional Unity Catalog name.")
    parser.add_argument("--schema", default="default", help="Target schema/database.")
    parser.add_argument("--mode", default="overwrite", choices=["overwrite", "append"], help="Delta write mode.")
    return parser.parse_args()


def table_name(catalog: str | None, schema: str, table: str) -> str:
    if catalog:
        return f"`{catalog}`.`{schema}`.`{table}`"
    return f"`{schema}`.`{table}`"


def normalize_source_path(source_path: str) -> str:
    return source_path.rstrip("/")


def ensure_schema(spark: SparkSession, catalog: str | None, schema: str) -> None:
    if catalog:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`")
    else:
        spark.sql(f"CREATE DATABASE IF NOT EXISTS `{schema}`")


def load_bronze_json(spark: SparkSession, source_path: str, catalog: str | None, schema: str, mode: str) -> None:
    df = spark.read.json(f"{source_path}/facilities.jsonl")
    df.write.format("delta").mode(mode).option("overwriteSchema", "true").saveAsTable(
        table_name(catalog, schema, "facilities_bronze_json")
    )


def load_csv_tables(spark: SparkSession, source_path: str, catalog: str | None, schema: str, mode: str) -> None:
    for table, filename in TABLES.items():
        df = (
            spark.read.option("header", "true")
            .option("multiLine", "true")
            .option("escape", '"')
            .csv(f"{source_path}/{filename}")
        )

        # Keep JSON payload columns queryable without forcing a rigid schema.
        if "raw_fields_json" in df.columns:
            df = df.withColumn("raw_fields_map", from_json(col("raw_fields_json"), MapType(StringType(), StringType())))

        df.write.format("delta").mode(mode).option("overwriteSchema", "true").saveAsTable(
            table_name(catalog, schema, table)
        )


def main() -> None:
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    source_path = normalize_source_path(args.source_path)

    ensure_schema(spark, args.catalog, args.schema)
    load_bronze_json(spark, source_path, args.catalog, args.schema, args.mode)
    load_csv_tables(spark, source_path, args.catalog, args.schema, args.mode)

    print(
        {
            "source_path": source_path,
            "catalog": args.catalog,
            "schema": args.schema,
            "mode": args.mode,
            "tables": ["facilities_bronze_json", *TABLES.keys()],
        }
    )


if __name__ == "__main__":
    main()
