
from pathlib import Path

import pyarrow.parquet as pq


DATA_DIR = Path("/app/data/processed")

EXPECTED_ROWS = {
    "item_properties_part1.parquet": 10_999_999,
    "item_properties_part2.parquet": 9_275_903,
}


def validate_file(filename, expected_rows):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    parquet_file = pq.ParquetFile(path)

    actual_rows = parquet_file.metadata.num_rows
    columns = parquet_file.schema_arrow.names

    print(f"\nFILE: {filename}")
    print("Rows:", f"{actual_rows:,}")
    print("Expected:", f"{expected_rows:,}")
    print("Row groups:", parquet_file.num_row_groups)
    print("Columns:", columns)

    if actual_rows != expected_rows:
        raise ValueError(
            f"Row count mismatch in {filename}"
        )

    required_columns = [
        "timestamp",
        "itemid",
        "property",
        "value"
    ]

    if columns != required_columns:
        raise ValueError(
            f"Unexpected columns in {filename}"
        )

    # Read only five records for inspection
    sample_batch = next(
        parquet_file.iter_batches(batch_size=5)
    )

    print("\nSample records:")
    print(sample_batch.to_pandas().to_string(index=False))

    print("Validation: PASSED")


def main():

    print("RETAILROCKET PARQUET VALIDATION")

    for filename, expected_rows in EXPECTED_ROWS.items():
        validate_file(filename, expected_rows)

    print("\nALL PRODUCT PROPERTY FILES VALIDATED!")


if __name__ == "__main__":
    main()
