
import duckdb

con = duckdb.connect()

files = [
    "/app/data/processed/item_properties_part1.parquet",
    "/app/data/processed/item_properties_part2.parquet",
]

for file_path in files:
    print("\nInspecting:", file_path)

    query = f"""
        DESCRIBE
        SELECT *
        FROM read_parquet('{file_path}')
    """

    schema = con.execute(query).fetchall()

    for column in schema:
        print("Column:", column[0], "| Data type:", column[1])

con.close()
