"""
delta_lakehouse.py
===================

Data Engineering course project — Delta Lakehouse pipeline.

This module implements a classic Bronze / Silver / Gold Lakehouse
architecture on top of PySpark + Delta Lake (delta-spark):

    Bronze : raw ingestion of the source CSV, written as-is (append mode)
             into a Delta table. No transformations except adding
             ingestion metadata — this is the "single source of truth"
             landing zone.

    Silver : cleaned/conformed data. Reads Bronze, removes duplicate
             rows, trims whitespace from string columns, drops rows
             with a null ticket_id, and writes the result as a Delta
             table (overwrite, since Silver is a fully-recomputed view
             of the current Bronze state).

    Gold   : business-level aggregation. Reads Silver and produces
             ticket counts grouped by priority and status, written as
             a Delta table for downstream BI/reporting consumption.

    Upsert : a standalone demonstration of DeltaTable.merge() (i.e. a
             SQL MERGE / upsert) against the Silver Delta table, using
             a small in-memory batch of "incoming" ticket updates.

Directory layout produced by this script (relative to the project
root, i.e. the directory this script is executed from):

    data/raw/customer_support_tickets.csv   <- expected input CSV
    data/lakehouse/bronze/tickets           <- Bronze Delta table
    data/lakehouse/silver/tickets           <- Silver Delta table
    data/lakehouse/gold/ticket_counts       <- Gold Delta table

Run standalone with:

    python -m src.lakehouse.delta_lakehouse

or simply:

    python src/lakehouse/delta_lakehouse.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from delta import configure_spark_with_delta_pip
from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# Centralizing all paths here means the rest of the script (and any unit
# tests) can simply import these constants instead of hard-coding strings.

RAW_CSV_PATH = "data/raw/customer_support_tickets.csv"

BRONZE_PATH = "data/lakehouse/bronze/tickets"
SILVER_PATH = "data/lakehouse/silver/tickets"
GOLD_PATH = "data/lakehouse/gold/ticket_counts"


# --------------------------------------------------------------------------
# Spark / Delta session bootstrap
# --------------------------------------------------------------------------
def get_spark_session(app_name: str = "DeltaLakehouseProject") -> SparkSession:
    """
    Build (or fetch) a SparkSession that is wired up for Delta Lake.

    `configure_spark_with_delta_pip` takes care of adding the correct
    delta-spark JARs to the Spark builder so that `DeltaTable` and the
    "delta" data source work out of the box, without the caller having
    to manually manage --packages / spark.jars.
    """
    builder = (
        SparkSession.builder.appName(app_name)
        # Register the Delta SQL extensions (needed for MERGE, VACUUM, etc.)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        # Tell Spark to resolve the "delta" catalog implementation.
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # Running locally for the course project; adjust master as needed.
        .master("local[*]")
    )

    spark = configure_spark_with_delta_pip(builder).getOrCreate()

    # Keep the console output readable during grading/demo runs.
    spark.sparkContext.setLogLevel("WARN")

    return spark


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _normalize_column_names(df: DataFrame) -> DataFrame:
    """
    Normalize raw CSV headers into clean snake_case column names.

    Source CSVs frequently have headers like "Ticket ID" or
    "Ticket Priority" with spaces/mixed case. Normalizing them up
    front means every downstream layer can rely on predictable,
    SQL-friendly column names (e.g. `ticket_id`, `ticket_priority`).
    """
    renamed = df
    for original_name in df.columns:
        clean_name = (
            original_name.strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
        )
        if clean_name != original_name:
            renamed = renamed.withColumnRenamed(original_name, clean_name)
    return renamed


def _first_matching_column(df: DataFrame, candidates: list[str]) -> str | None:
    """Return the first column name from `candidates` that exists in `df`."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


# --------------------------------------------------------------------------
# BRONZE LAYER
# --------------------------------------------------------------------------
def create_bronze(spark: SparkSession, raw_csv_path: str = RAW_CSV_PATH,
                   bronze_path: str = BRONZE_PATH) -> DataFrame:
    """
    Ingest the raw CSV into the Bronze Delta table.

    Bronze is the immutable landing zone: we do NOT clean or drop
    anything here (that is Silver's job). We only:
      1. Read the CSV with a permissive/inferred schema.
      2. Normalize column names to snake_case for usability downstream.
      3. Stamp each row with ingestion metadata (timestamp + source file)
         so that later layers/audits can trace lineage.
      4. Append the result to the Bronze Delta table.

    Using `mode("append")` means Bronze accumulates history every time
    this function runs against new source files, which mirrors how a
    real ingestion job behaves (new data arrives incrementally).
    """
    print(f"[BRONZE] Reading raw CSV from: {raw_csv_path}")

    raw_df = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        # Multiline/quote options guard against free-text ticket
        # descriptions that may contain embedded commas or newlines.
        .option("multiLine", "true")
        .option("escape", '"')
        .csv(raw_csv_path)
    )

    bronze_df = (
        _normalize_column_names(raw_df)
        .withColumn("_ingestion_timestamp", F.lit(datetime.now(timezone.utc).isoformat()))
        .withColumn("_source_file", F.lit(os.path.basename(raw_csv_path)))
    )

    print(f"[BRONZE] Writing {bronze_df.count()} rows (append mode) to: {bronze_path}")

    (
        bronze_df.write.format("delta")
        .mode("append")
        # mergeSchema guards against minor schema drift between ingestion
        # runs (e.g. a new column appearing in a later CSV export).
        .option("mergeSchema", "true")
        .save(bronze_path)
    )

    return bronze_df


# --------------------------------------------------------------------------
# SILVER LAYER
# --------------------------------------------------------------------------
def create_silver(spark: SparkSession, bronze_path: str = BRONZE_PATH,
                   silver_path: str = SILVER_PATH) -> DataFrame:
    """
    Clean and conform the Bronze data into the Silver Delta table.

    Transformations applied (per the project requirements):
      1. Read Bronze.
      2. Remove duplicate rows (exact duplicates across all columns).
      3. Trim leading/trailing whitespace from every string column.
      4. Drop rows where `ticket_id` is null (ticket_id is our primary
         business key — a row without it is unusable downstream).

    Silver is written with `mode("overwrite")` because it always
    represents the fully re-derived, de-duplicated view of the
    *current* Bronze contents (Bronze is append-only history, Silver
    is the "clean current state" built from it).
    """
    print(f"[SILVER] Reading Bronze Delta table from: {bronze_path}")
    bronze_df = spark.read.format("delta").load(bronze_path)

    # Identify the ticket_id column robustly, in case the source CSV
    # header was e.g. "Ticket ID" -> normalized to "ticket_id".
    ticket_id_col = _first_matching_column(bronze_df, ["ticket_id", "id"])
    if ticket_id_col is None:
        raise ValueError(
            "Could not locate a ticket_id column in the Bronze table. "
            f"Available columns: {bronze_df.columns}"
        )

    # --- Step 1: trim whitespace on every string (StringType) column ---
    string_columns = [
        field.name for field in bronze_df.schema.fields
        if isinstance(field.dataType, T.StringType)
    ]
    trimmed_df = bronze_df
    for col_name in string_columns:
        trimmed_df = trimmed_df.withColumn(col_name, F.trim(F.col(col_name)))

    # --- Step 2: remove exact duplicate rows ---
    deduped_df = trimmed_df.dropDuplicates()

    # --- Step 3: drop rows with a null ticket_id ---
    # Also treat an empty string (post-trim) as "missing" for robustness.
    silver_df = deduped_df.filter(
        F.col(ticket_id_col).isNotNull() & (F.col(ticket_id_col) != "")
    )

    # Standardize the primary key column name to `ticket_id` if it was
    # sourced from a differently-named column (e.g. just "id").
    if ticket_id_col != "ticket_id":
        silver_df = silver_df.withColumnRenamed(ticket_id_col, "ticket_id")

    rows_in, rows_out = bronze_df.count(), silver_df.count()
    print(f"[SILVER] Bronze rows: {rows_in} -> Silver rows after cleaning: {rows_out}")

    print(f"[SILVER] Writing cleaned data (overwrite mode) to: {silver_path}")
    (
        silver_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(silver_path)
    )

    return silver_df


# --------------------------------------------------------------------------
# GOLD LAYER
# --------------------------------------------------------------------------
def create_gold(spark: SparkSession, silver_path: str = SILVER_PATH,
                 gold_path: str = GOLD_PATH) -> DataFrame:
    """
    Build the Gold aggregate table: ticket counts by priority and status.

    Gold tables are business-ready, typically small, highly-aggregated
    datasets meant to be consumed directly by BI dashboards or
    analysts. Here we group the Silver (clean) data by ticket priority
    and ticket status and count the tickets in each bucket.
    """
    print(f"[GOLD] Reading Silver Delta table from: {silver_path}")
    silver_df = spark.read.format("delta").load(silver_path)

    # Robustly locate the priority/status columns regardless of the
    # exact source header naming (e.g. "ticket_priority" vs "priority").
    priority_col = _first_matching_column(
        silver_df, ["priority", "ticket_priority"]
    )
    status_col = _first_matching_column(
        silver_df, ["status", "ticket_status"]
    )
    if priority_col is None or status_col is None:
        raise ValueError(
            "Could not locate priority/status columns in the Silver table. "
            f"Available columns: {silver_df.columns}"
        )

    gold_df = (
        silver_df.groupBy(F.col(priority_col).alias("priority"),
                           F.col(status_col).alias("status"))
        .agg(F.count(F.lit(1)).alias("ticket_count"))
        .orderBy(F.desc("ticket_count"))
    )

    print(f"[GOLD] Writing aggregated ticket counts (overwrite mode) to: {gold_path}")
    (
        gold_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(gold_path)
    )

    gold_df.show(truncate=False)

    return gold_df


# --------------------------------------------------------------------------
# UPSERT DEMONSTRATION (DeltaTable.merge)
# --------------------------------------------------------------------------
def demonstrate_upsert(spark: SparkSession, silver_path: str = SILVER_PATH) -> None:
    """
    Demonstrate an upsert (MERGE) into the Silver Delta table using
    DeltaTable.merge().

    We simulate a small batch of "incoming" ticket updates:
      - One row matches an existing ticket_id -> it should UPDATE
        the `status` field of that existing record.
      - One row has a brand-new ticket_id -> it should be INSERTed
        as a new record.

    This mirrors a real-world CDC (change-data-capture) scenario where
    a downstream system periodically ships changed/new tickets and the
    Lakehouse needs to reconcile them into the Silver table without
    a full overwrite.
    """
    print(f"[UPSERT] Loading Delta table for merge target: {silver_path}")
    silver_delta_table = DeltaTable.forPath(spark, silver_path)

    # Grab one real existing ticket_id from Silver so the "UPDATE" branch
    # of the merge has something concrete to match against.
    existing_row = (
        silver_delta_table.toDF()
        .select("ticket_id")
        .limit(1)
        .collect()
    )
    if not existing_row:
        print("[UPSERT] Silver table is empty — skipping merge demonstration.")
        return

    existing_ticket_id = existing_row[0]["ticket_id"]

    # A synthetic "new" ticket_id, guaranteed not to collide with real data.
    new_ticket_id = "SYNTHETIC-NEW-TICKET-0001"

    updates_df = spark.createDataFrame(
        [
            # (ticket_id, status) -> will UPDATE the matching existing row
            (existing_ticket_id, "Closed"),
            # (ticket_id, status) -> will INSERT as a brand-new row
            (new_ticket_id, "Open"),
        ],
        schema=T.StructType(
            [
                T.StructField("ticket_id", T.StringType(), True),
                T.StructField("status", T.StringType(), True),
            ]
        ),
    )

    print(
        "[UPSERT] Merging incoming batch "
        f"(update ticket_id={existing_ticket_id}, insert ticket_id={new_ticket_id})"
    )

    (
        silver_delta_table.alias("target")
        .merge(
            source=updates_df.alias("source"),
            condition="target.ticket_id = source.ticket_id",
        )
        # Existing ticket_id -> update just the status column.
        .whenMatchedUpdate(set={"status": "source.status"})
        # New ticket_id -> insert ticket_id and status; other Silver
        # columns will be null for this synthetic demo row.
        .whenNotMatchedInsert(
            values={"ticket_id": "source.ticket_id", "status": "source.status"}
        )
        .execute()
    )

    print("[UPSERT] Merge complete. Post-merge sample of affected rows:")
    silver_delta_table.toDF().filter(
        F.col("ticket_id").isin([existing_ticket_id, new_ticket_id])
    ).show(truncate=False)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main() -> None:
    """
    Orchestrate the full Bronze -> Silver -> Gold pipeline, followed by
    a standalone demonstration of an upsert (MERGE) against Silver.
    """
    spark = get_spark_session()

    try:
        create_bronze(spark, RAW_CSV_PATH, BRONZE_PATH)
        create_silver(spark, BRONZE_PATH, SILVER_PATH)
        create_gold(spark, SILVER_PATH, GOLD_PATH)
        demonstrate_upsert(spark, SILVER_PATH)

        print("\n[MAIN] Lakehouse pipeline finished successfully.")
        print(f"[MAIN] Bronze table -> {BRONZE_PATH}")
        print(f"[MAIN] Silver table -> {SILVER_PATH}")
        print(f"[MAIN] Gold table   -> {GOLD_PATH}")
    finally:
        # Always release the Spark session, even if a stage above fails,
        # so repeated local/test runs don't leak JVM processes.
        spark.stop()


if __name__ == "__main__":
    main()