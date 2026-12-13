
from pathlib import Path
import duckdb

file_path = Path(
    "/app/data/processed/product_feature_documents.parquet"
)

if not file_path.exists():
    raise FileNotFoundError(file_path)

connection = duckdb.connect()

try:
    query = """
        SELECT
            item_id,
            feature_count,
            LEFT(feature_text, 200) AS features
        FROM read_parquet(
            '/app/data/processed/product_feature_documents.parquet'
        )
        LIMIT 5
    """

    result = connection.execute(query).fetchdf()

    print("\nPRODUCT FEATURE DOCUMENTS")
    print(result.to_string(index=False))

finally:
    connection.close()
