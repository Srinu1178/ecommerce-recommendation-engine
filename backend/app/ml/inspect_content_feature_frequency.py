
from pathlib import Path

import duckdb

FILE = Path(
    "/app/data/processed/historical_product_documents.parquet"
)

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

print("INSPECTING CONTENT FEATURE FREQUENCY")

query = f"""
WITH tokens AS (
    SELECT
        item_id,
        unnest(string_split(feature_text, ' ')) AS token
    FROM read_parquet('{FILE.as_posix()}')
),

frequency AS (
    SELECT
        token,
        COUNT(DISTINCT item_id) AS product_count
    FROM tokens
    GROUP BY token
)

SELECT
    COUNT(*) AS unique_features,
    MIN(product_count) AS minimum_products,
    MAX(product_count) AS maximum_products,
    AVG(product_count) AS average_products
FROM frequency
"""

print("\n1. FEATURE FREQUENCY SUMMARY")

print(con.execute(query).fetchone())

print("\n2. MOST COMMON FEATURES")

rows = con.execute(f"""
WITH tokens AS (
    SELECT
        item_id,
        unnest(string_split(feature_text, ' ')) AS token
    FROM read_parquet('{FILE.as_posix()}')
)

SELECT
    token,
    COUNT(DISTINCT item_id) AS product_count
FROM tokens
GROUP BY token
ORDER BY product_count DESC
LIMIT 20
""").fetchall()

for row in rows:
    print(row)

print("\n3. RAREST FEATURES")

rows = con.execute(f"""
WITH tokens AS (
    SELECT
        item_id,
        unnest(string_split(feature_text, ' ')) AS token
    FROM read_parquet('{FILE.as_posix()}')
)

SELECT
    token,
    COUNT(DISTINCT item_id) AS product_count
FROM tokens
GROUP BY token
HAVING COUNT(DISTINCT item_id) >= 2
ORDER BY product_count ASC
LIMIT 20
""").fetchall()

for row in rows:
    print(row)

print("\nINSPECTION COMPLETED")

con.close()
