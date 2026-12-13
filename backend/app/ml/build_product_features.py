
from pathlib import Path

import duckdb


DATA_DIR = Path("/app/data")
PROCESSED_DIR = DATA_DIR / "processed"

PROPERTY_FILE = PROCESSED_DIR / "item_properties_latest.parquet"
CATEGORY_FILE = DATA_DIR / "raw" / "category_tree.csv"

OUTPUT_FILE = PROCESSED_DIR / "product_features.parquet"
TEMP_DIR = PROCESSED_DIR / "duckdb_tmp"


def main():

    # Verify input files
    for path in [PROPERTY_FILE, CATEGORY_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    try:
        # Protect laptop memory
        con.execute("SET memory_limit = '2GB'")
        con.execute("SET threads = 2")
        con.execute(
            f"SET temp_directory = '{TEMP_DIR}'"
        )
        con.execute("SET preserve_insertion_order = false")

        print("Reading consolidated product properties...")

        # Keep original product-property information
        # Add parent category as an additional feature
        query = f"""
        COPY (
            WITH properties AS (

                SELECT DISTINCT
                    CAST(itemid AS BIGINT) AS item_id,
                    CAST(property AS VARCHAR) AS feature_name,
                    CAST(value AS VARCHAR) AS feature_value,
                    CAST(timestamp AS BIGINT) AS property_timestamp

                FROM read_parquet('{PROPERTY_FILE}')
            ),

            parent_features AS (

                SELECT
                    p.item_id,
                    'category_parent_id' AS feature_name,
                    CAST(c.parentid AS VARCHAR) AS feature_value,
                    p.property_timestamp

                FROM properties p

                JOIN read_csv_auto('{CATEGORY_FILE}') c

                ON TRY_CAST(p.feature_value AS BIGINT)
                    = c.categoryid

                WHERE
                    p.feature_name = 'categoryid'
                    AND c.parentid IS NOT NULL
            )

            SELECT
                item_id,
                feature_name,
                feature_value,
                property_timestamp

            FROM (
                SELECT * FROM properties

                UNION ALL

                SELECT * FROM parent_features
            )

            WHERE
                feature_value IS NOT NULL
                AND TRIM(feature_value) != ''

        )
        TO '{OUTPUT_FILE}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            ROW_GROUP_SIZE 100000
        )
        """

        print("Building product features...")
        con.execute(query)

        # Dataset statistics
        stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS feature_rows,
                COUNT(DISTINCT item_id) AS products,
                COUNT(DISTINCT feature_name) AS feature_types

            FROM read_parquet('{OUTPUT_FILE}')
            """
        ).fetchone()

        print("\nPRODUCT FEATURE DATASET CREATED")
        print("Feature records:", f"{stats[0]:,}")
        print("Unique products:", f"{stats[1]:,}")
        print("Feature types:", f"{stats[2]:,}")
        print("Output:", OUTPUT_FILE)

        # Check duplicate product-property combinations
        duplicates = con.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT item_id, feature_name
                FROM read_parquet('{OUTPUT_FILE}')
                GROUP BY item_id, feature_name
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]

        print(
            "Product-property combinations with multiple values:",
            f"{duplicates:,}"
        )

    finally:
        con.close()


if __name__ == "__main__":
    main()
