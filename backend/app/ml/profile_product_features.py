
from pathlib import Path

import duckdb


DATA_DIR = Path("/app/data")
PROCESSED_DIR = DATA_DIR / "processed"

FEATURE_FILE = PROCESSED_DIR / "product_features.parquet"
CATEGORY_FILE = DATA_DIR / "raw" / "category_tree.csv"

TEMP_DIR = PROCESSED_DIR / "duckdb_tmp"


def main():

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)

    if not CATEGORY_FILE.exists():
        raise FileNotFoundError(CATEGORY_FILE)

    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    try:
        con.execute("SET memory_limit = '2GB'")
        con.execute("SET threads = 2")
        con.execute(
            f"SET temp_directory = '{TEMP_DIR}'"
        )

        feature_path = str(FEATURE_FILE)
        category_path = str(CATEGORY_FILE)

        con.execute(f"""
            CREATE VIEW features AS
            SELECT *
            FROM read_parquet('{feature_path}')
        """)

        print("\nPRODUCT FEATURE DATA QUALITY REPORT")
        print("=" * 55)

        # 1. General statistics
        stats = con.execute("""
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT item_id) AS unique_products,
                COUNT(DISTINCT feature_name) AS feature_types,
                COUNT(*) FILTER (
                    WHERE feature_value IS NULL
                    OR TRIM(feature_value) = ''
                ) AS missing_values
            FROM features
        """).fetchone()

        print("\nGENERAL STATISTICS")
        print("Feature records:", f"{stats[0]:,}")
        print("Unique products:", f"{stats[1]:,}")
        print("Feature types:", f"{stats[2]:,}")
        print("Missing values:", f"{stats[3]:,}")

        # 2. Category coverage
        category_stats = con.execute(f"""
            WITH products AS (
                SELECT DISTINCT item_id
                FROM features
            ),
            categorized AS (
                SELECT DISTINCT item_id
                FROM features
                WHERE feature_name = 'categoryid'
            )
            SELECT
                (SELECT COUNT(*) FROM products),
                (SELECT COUNT(*) FROM categorized),
                (
                    SELECT COUNT(*)
                    FROM products p
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM categorized c
                        WHERE c.item_id = p.item_id
                    )
                )
        """).fetchone()

        print("\nCATEGORY COVERAGE")
        print("Total products:", f"{category_stats[0]:,}")
        print("Products with category:", f"{category_stats[1]:,}")
        print("Products without category:", f"{category_stats[2]:,}")

        # 3. Check invalid category references
        invalid_categories = con.execute(f"""
            SELECT COUNT(DISTINCT f.feature_value)
            FROM features f
            LEFT JOIN read_csv_auto('{category_path}') c
                ON TRY_CAST(f.feature_value AS BIGINT)
                    = c.categoryid
            WHERE f.feature_name = 'categoryid'
              AND c.categoryid IS NULL
        """).fetchone()[0]

        print("\nCATEGORY VALIDATION")
        print(
            "Category values without hierarchy match:",
            f"{invalid_categories:,}"
        )

        # 4. Check product-property combinations
        multiple_values = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT item_id, feature_name
                FROM features
                GROUP BY item_id, feature_name
                HAVING COUNT(DISTINCT feature_value) > 1
            )
        """).fetchone()[0]

        print("\nPROPERTY VALIDATION")
        print(
            "Product-property pairs with multiple values:",
            f"{multiple_values:,}"
        )

        # 5. Identify most common properties
        property_summary = con.execute("""
            SELECT
                feature_name,
                COUNT(*) AS records,
                COUNT(DISTINCT item_id) AS products,
                COUNT(DISTINCT feature_value) AS unique_values
            FROM features
            GROUP BY feature_name
            ORDER BY records DESC
            LIMIT 15
        """).fetchdf()

        print("\nTOP 15 FEATURES")
        print(property_summary.to_string(index=False))

        # Save property statistics
        output_file = PROCESSED_DIR / "feature_quality_report.csv"

        property_summary.to_csv(
            output_file,
            index=False
        )

        print("\nReport saved:", output_file)

        print("\nDATA QUALITY ANALYSIS COMPLETED")

    finally:
        con.close()


if __name__ == "__main__":
    main()
