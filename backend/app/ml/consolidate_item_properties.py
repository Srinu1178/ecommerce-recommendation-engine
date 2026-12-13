
from pathlib import Path
import os

import duckdb
import pyarrow.parquet as pq


DATA_DIR = Path("/app/data/processed")

PART1 = DATA_DIR / "item_properties_part1.parquet"
PART2 = DATA_DIR / "item_properties_part2.parquet"

OUTPUT = DATA_DIR / "item_properties_latest.parquet"
TEMP_OUTPUT = DATA_DIR / "item_properties_latest.parquet.tmp"

TEMP_DIR = DATA_DIR / "duckdb_tmp"

EXPECTED_ROWS = {
    PART1.name: 10_999_999,
    PART2.name: 9_275_903,
}

REQUIRED_COLUMNS = [
    "timestamp",
    "itemid",
    "property",
    "value"
]


def sql_path(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def main():

    # 1. Verify source files
    for path in [PART1, PART2]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing Parquet file: {path}"
            )

        metadata = pq.ParquetFile(path).metadata
        columns = pq.ParquetFile(path).schema_arrow.names

        if metadata.num_rows != EXPECTED_ROWS[path.name]:
            raise ValueError(
                f"Unexpected row count in {path.name}: "
                f"{metadata.num_rows}"
            )

        if columns != REQUIRED_COLUMNS:
            raise ValueError(
                f"Unexpected columns in {path.name}: {columns}"
            )

        print(
            f"Verified {path.name}: "
            f"{metadata.num_rows:,} rows"
        )

    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Create DuckDB connection
    connection = duckdb.connect(database=":memory:")

    try:
        # Restrict memory usage for the 8 GB laptop
        connection.execute("SET memory_limit = '2GB'")
        connection.execute("SET threads = 2")

        connection.execute(
            f"SET temp_directory = {sql_path(TEMP_DIR)}"
        )

        connection.execute(
            "SET preserve_insertion_order = false"
        )

        source_files = (
            f"[{sql_path(PART1)}, {sql_path(PART2)}]"
        )

        # 3. Count original records
        source_count = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet({source_files})
            """
        ).fetchone()[0]

        print(f"\nTotal source records: {source_count:,}")

        # 4. Remove old temporary output if present
        if TEMP_OUTPUT.exists():
            TEMP_OUTPUT.unlink()

        print("\nConsolidating latest product properties...")
        print("Processing may use temporary disk space.")

        # 5. Keep latest timestamp for each item-property pair.
        # DENSE_RANK preserves different values at the same
        # latest timestamp. DISTINCT removes exact duplicates.
        query = f"""
        COPY (
            SELECT DISTINCT
                timestamp,
                itemid,
                property,
                value
            FROM (
                SELECT
                    timestamp,
                    itemid,
                    property,
                    value,

                    DENSE_RANK() OVER (
                        PARTITION BY itemid, property
                        ORDER BY timestamp DESC
                    ) AS recency_rank

                FROM read_parquet({source_files})
            ) ranked

            WHERE recency_rank = 1

        )
        TO {sql_path(TEMP_OUTPUT)}
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            ROW_GROUP_SIZE 100000
        )
        """

        connection.execute(query)

        # 6. Replace final file only after successful processing
        if not TEMP_OUTPUT.exists():
            raise RuntimeError("Consolidated output was not created")

        os.replace(TEMP_OUTPUT, OUTPUT)

        # 7. Verify final Parquet metadata
        output_file = pq.ParquetFile(OUTPUT)
        output_rows = output_file.metadata.num_rows

        print("\nCONSOLIDATION COMPLETED")
        print(f"Original records: {source_count:,}")
        print(f"Latest property records: {output_rows:,}")
        print(
            "Output size:",
            f"{OUTPUT.stat().st_size / (1024 ** 2):.2f} MB"
        )
        print(f"Output file: {OUTPUT}")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
