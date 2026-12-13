
from pathlib import Path
import os

import duckdb
import pyarrow.parquet as pq


DATA_DIR = Path("/app/data/processed")

INPUT_FILE = DATA_DIR / "product_features.parquet"

OUTPUT_FILE = DATA_DIR / "product_feature_documents.parquet"

TEMP_FILE = DATA_DIR / "product_feature_documents.tmp.parquet"

TEMP_DIR = DATA_DIR / "duckdb_tmp"


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if TEMP_FILE.exists():
        TEMP_FILE.unlink()

    con = duckdb.connect(database=":memory:")

    try:
        # Limit resource usage on the 8 GB laptop
        con.execute("SET memory_limit = '2GB'")
        con.execute("SET threads = 2")

        temp_path = str(TEMP_DIR).replace("'", "''")

        con.execute(
            f"SET temp_directory = '{temp_path}'"
        )

        con.execute("SET preserve_insertion_order = false")

        input_path = str(INPUT_FILE).replace("'", "''")
        output_path = str(TEMP_FILE).replace("'", "''")

        print("Reading product features...")

        query = f"""
        COPY (

            WITH useful_properties AS (

                SELECT feature_name

                FROM read_parquet('{input_path}')

                GROUP BY feature_name

                HAVING COUNT(DISTINCT feature_value) > 1
            ),

            selected_features AS (

                SELECT
                    f.item_id,
                    f.feature_name,
                    f.feature_value

                FROM read_parquet('{input_path}') f

                INNER JOIN useful_properties u
                    ON f.feature_name = u.feature_name

                WHERE
                    f.feature_value IS NOT NULL
                    AND TRIM(f.feature_value) != ''
            ),

            feature_tokens AS (

                SELECT
                    item_id,

                    'p_' ||
                    regexp_replace(
                        feature_name,
                        '[^A-Za-z0-9_]+',
                        '_',
                        'g'
                    ) ||
                    '_v_' ||
                    regexp_replace(
                        feature_value,
                        '[^A-Za-z0-9_]+',
                        '_',
                        'g'
                    ) AS token

                FROM selected_features
            )

            SELECT
                item_id,

                string_agg(
                    DISTINCT token,
                    ' ' ORDER BY token
                ) AS feature_text,

                COUNT(DISTINCT token) AS feature_count

            FROM feature_tokens

            GROUP BY item_id

        )
        TO '{output_path}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD,
            ROW_GROUP_SIZE 100000
        )
        """

        print("Creating one feature document per product...")

        con.execute(query)

        if not TEMP_FILE.exists():
            raise RuntimeError("Feature output was not created")

        # Validate before replacing the final output
        parquet = pq.ParquetFile(TEMP_FILE)

        total_products = parquet.metadata.num_rows

        if total_products == 0:
            raise ValueError("No product documents were generated")

        os.replace(TEMP_FILE, OUTPUT_FILE)

        print("\nPRODUCT FEATURE DOCUMENTS CREATED")
        print("Products:", f"{total_products:,}")
        print("Output:", OUTPUT_FILE)
        print(
            "File size:",
            f"{OUTPUT_FILE.stat().st_size / (1024 ** 2):.2f} MB"
        )

        # Display a small sample
        sample = con.execute(
            f"""
            SELECT item_id, feature_count, feature_text
            FROM read_parquet('{OUTPUT_FILE}')
            LIMIT 3
            """
        ).fetchall()

        print("\nSAMPLE PRODUCTS")

        for row in sample:
            print("\nProduct ID:", row[0])
            print("Feature count:", row[1])
            print("Features:", row[2][:500])

    finally:
        con.close()


if __name__ == "__main__":
    main()
