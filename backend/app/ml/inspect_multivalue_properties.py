
import duckdb

con = duckdb.connect()

FILE = "/app/data/processed/item_properties_latest.parquet"

properties = ["283", "888", "202", "6", "28"]

for prop in properties:
    print(f"\n{'=' * 60}")
    print(f"PROPERTY: {prop}")
    print("=" * 60)

    query = """
        SELECT
            value,
            COUNT(*) AS product_count
        FROM read_parquet(?)
        WHERE property = ?
        GROUP BY value
        ORDER BY product_count DESC
        LIMIT 10
    """

    rows = con.execute(query, [FILE, prop]).fetchall()

    for value, count in rows:
        print(f"Value: {value} | Products: {count}")

con.close()
