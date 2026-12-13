import duckdb

con = duckdb.connect()

PART1 = "/app/data/processed/item_properties_part1.parquet"
PART2 = "/app/data/processed/item_properties_part2.parquet"

CUTOFF = 1440160551107

print("LOADING HISTORICAL PROPERTIES")

con.execute(f"""
    CREATE TEMP TABLE latest_properties AS

    SELECT itemid, property, value
    FROM (
        SELECT
            itemid,
            property,
            value,
            ROW_NUMBER() OVER (
                PARTITION BY itemid, property
                ORDER BY timestamp DESC
            ) AS rn
        FROM (
            SELECT * FROM read_parquet('{PART1}')
            UNION ALL
            SELECT * FROM read_parquet('{PART2}')
        )
        WHERE timestamp <= {CUTOFF}
    )
    WHERE rn = 1
""")

print("Historical properties loaded.")

print("\n1. PROPERTY STATISTICS")

stats = con.execute("""
    SELECT
        property,
        COUNT(*) AS product_count,
        COUNT(DISTINCT value) AS unique_values,
        ROUND(
            COUNT(*) * 100.0 /
            (SELECT COUNT(DISTINCT itemid)
             FROM latest_properties),
            2
        ) AS product_coverage
    FROM latest_properties
    GROUP BY property
    ORDER BY product_count DESC
    LIMIT 25
""").fetchall()

for row in stats:
    print(row)

print("\n2. MOST COMMON PROPERTY VALUES")

common_values = con.execute("""
    SELECT
        property,
        value,
        COUNT(*) AS product_count
    FROM latest_properties
    GROUP BY property, value
    ORDER BY product_count DESC
    LIMIT 20
""").fetchall()

for row in common_values:
    print(row)

print("\n3. CATEGORY DISTRIBUTION")

categories = con.execute("""
    SELECT
        value AS category_id,
        COUNT(DISTINCT itemid) AS product_count
    FROM latest_properties
    WHERE property = 'categoryid'
    GROUP BY value
    ORDER BY product_count DESC
    LIMIT 20
""").fetchall()

for row in categories:
    print(row)

print("\n4. MULTI-VALUE PROPERTY ANALYSIS")

multi = con.execute("""
    SELECT
        property,
        COUNT(*) AS product_count,
        SUM(
            CASE
                WHEN length(trim(value)) -
                     length(replace(trim(value), ' ', '')) > 0
                THEN 1 ELSE 0
            END
        ) AS multi_value_products
    FROM latest_properties
    GROUP BY property
    ORDER BY multi_value_products DESC
    LIMIT 20
""").fetchall()

for row in multi:
    print(row)

print("\nFEATURE STATISTICS COMPLETED")

con.close()