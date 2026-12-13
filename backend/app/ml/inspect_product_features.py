import duckdb

con = duckdb.connect()

ARTIFACTS = "/app/data/processed"

PART1 = f"{ARTIFACTS}/item_properties_part1.parquet"
PART2 = f"{ARTIFACTS}/item_properties_part2.parquet"

CUTOFF = 1440160551107

PRODUCT_IDS = [
    349264,  # Top recommendation
    151670,  # Relevant product ranked 13
    41882,   # Relevant product ranked very low
    156142,  # Relevant product for another user
]

print("CHECKING SOURCE PROPERTY SCHEMA")

for path in [PART1, PART2]:
    print(f"\nFile: {path}")

    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{path}')"
    ).fetchall()

    for column in schema:
        print(column)

print("\nINSPECTING HISTORICAL PRODUCT PROPERTIES")

con.execute(f"""
    CREATE TEMP VIEW all_properties AS

    SELECT * FROM read_parquet('{PART1}')

    UNION ALL

    SELECT * FROM read_parquet('{PART2}')
""")

for product_id in PRODUCT_IDS:

    print("\n" + "=" * 60)
    print("PRODUCT ID:", product_id)

    rows = con.execute("""
        SELECT
            property,
            value,
            timestamp
        FROM (
            SELECT
                property,
                value,
                timestamp,
                ROW_NUMBER() OVER (
                    PARTITION BY property
                    ORDER BY timestamp DESC
                ) AS rn
            FROM all_properties
            WHERE itemid = ?
              AND timestamp <= ?
        )
        WHERE rn = 1
        ORDER BY property
    """, [product_id, CUTOFF]).fetchall()

    if not rows:
        print("No historical properties found.")
        continue

    print("Total properties:", len(rows))

    for property_id, value, timestamp in rows:
        print(
            f"Property: {property_id} | "
            f"Value: {value} | "
            f"Timestamp: {timestamp}"
        )

con.close()

print("\nINSPECTION COMPLETED")