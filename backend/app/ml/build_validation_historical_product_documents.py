
from pathlib import Path
import duckdb

# ---------------------------------
# CONFIGURATION
# ---------------------------------

CUTOFF = 1438968232766

DATA_DIR = Path("/app/data/processed")

OUTPUT_FILE = DATA_DIR / "validation_historical_product_documents.parquet"
TEMP_FILE = DATA_DIR / "validation_historical_product_documents_tmp.parquet"

PART1 = DATA_DIR / "item_properties_part1.parquet"
PART2 = DATA_DIR / "item_properties_part2.parquet"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------
# DUCKDB CONFIGURATION
# ---------------------------------

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")

temp_dir = DATA_DIR / "duckdb_tmp"
temp_dir.mkdir(parents=True, exist_ok=True)

con.execute(
    f"SET temp_directory = '{temp_dir.as_posix()}'"
)

print("BUILDING VALIDATION HISTORICAL PRODUCT DOCUMENTS")
print("Training cutoff:", CUTOFF)

# ---------------------------------
# CHECK HISTORICAL DATA
# ---------------------------------

eligible_count = con.execute(
    f"""
    SELECT COUNT(*)
    FROM read_parquet([
        '{PART1.as_posix()}',
        '{PART2.as_posix()}'
    ])
    WHERE timestamp <= {CUTOFF}
    """
).fetchone()[0]

print("Property records before cutoff:", eligible_count)

if eligible_count == 0:
    raise RuntimeError("No historical property records found.")

# ---------------------------------
# BUILD PRODUCT DOCUMENTS
# ---------------------------------

query = f"""
COPY (

    WITH eligible AS (

        SELECT DISTINCT
            timestamp,
            itemid,
            property,
            value

        FROM read_parquet([
            '{PART1.as_posix()}',
            '{PART2.as_posix()}'
        ])

        WHERE timestamp <= {CUTOFF}
    ),

    ranked AS (

        SELECT
            itemid,
            property,
            value,

            ROW_NUMBER() OVER (
                PARTITION BY itemid, property
                ORDER BY timestamp DESC, value DESC
            ) AS row_num

        FROM eligible
    ),

    latest AS (

        SELECT
            itemid,
            property,
            value

        FROM ranked

        WHERE row_num = 1
    ),

    varying_features AS (

        SELECT
            property

        FROM latest

        GROUP BY property

        HAVING COUNT(DISTINCT value) > 1
    ),

    split_values AS (

        SELECT
            l.itemid,
            l.property,
            trim(value_part) AS individual_value

        FROM latest l

        INNER JOIN varying_features v
            ON l.property = v.property

        CROSS JOIN UNNEST(
            string_split(l.value, ' ')
        ) AS t(value_part)

        WHERE trim(value_part) <> ''
    ),

    tokens AS (

        SELECT DISTINCT

            itemid,

            'p_' ||
            regexp_replace(
                lower(property),
                '[^a-z0-9]+',
                '_',
                'g'
            ) ||
            '_v_' ||

            regexp_replace(
                lower(individual_value),
                '[^a-z0-9]+',
                '_',
                'g'
            ) AS token

        FROM split_values
    )

    SELECT

        itemid AS item_id,

        COUNT(*) AS feature_count,

        string_agg(token, ' ') AS feature_text

    FROM tokens

    GROUP BY itemid

)

TO '{TEMP_FILE.as_posix()}'

(FORMAT PARQUET)
"""

# ---------------------------------
# EXECUTE DOCUMENT GENERATION
# ---------------------------------

print("\nGenerating validation product documents...")

con.execute(query)

if not TEMP_FILE.exists():
    raise RuntimeError("Validation documents were not created.")

if TEMP_FILE.stat().st_size == 0:
    raise RuntimeError("Validation documents file is empty.")

TEMP_FILE.replace(OUTPUT_FILE)

# ---------------------------------
# VALIDATE DOCUMENTS
# ---------------------------------

summary = con.execute(
    f"""
    SELECT
        COUNT(*) AS products,
        SUM(feature_count) AS total_features,
        AVG(feature_count) AS average_features

    FROM read_parquet('{OUTPUT_FILE.as_posix()}')
    """
).fetchone()

print("\nVALIDATION PRODUCT DOCUMENTS COMPLETED")
print("=" * 45)

print("Unique products:", summary[0])
print("Total features:", summary[1])
print("Average features per product:", round(summary[2], 2))

print(
    "File size (MB):",
    round(OUTPUT_FILE.stat().st_size / (1024 * 1024), 2)
)

print("Output:", OUTPUT_FILE)

print("\nVALIDATION DOCUMENTS GENERATED SUCCESSFULLY")

con.close()
