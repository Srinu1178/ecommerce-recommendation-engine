
from pathlib import Path
import os

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


RAW_DIR = Path("/app/data/raw")
PROCESSED_DIR = Path("/app/data/processed")

CHUNK_SIZE = 100_000

FILES = [
    "item_properties_part1.csv",
    "item_properties_part2.csv",
]


def process_file(filename):

    input_path = RAW_DIR / filename

    output_name = filename.replace(".csv", ".parquet")
    output_path = PROCESSED_DIR / output_name

    temp_path = PROCESSED_DIR / f"{output_name}.tmp"

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total_rows = 0
    writer = None

    print(f"\nProcessing: {filename}")

    try:
        reader = pd.read_csv(
            input_path,
            chunksize=CHUNK_SIZE,
            dtype={
                "timestamp": "int64",
                "itemid": "int64",
                "property": "string",
                "value": "string"
            },
            keep_default_na=False
        )

        for chunk_number, chunk in enumerate(reader, start=1):

            # Convert the current batch into an Arrow table
            table = pa.Table.from_pandas(
                chunk,
                preserve_index=False
            )

            # Initialize Parquet writer using the first batch schema
            if writer is None:
                writer = pq.ParquetWriter(
                    str(temp_path),
                    table.schema,
                    compression="snappy"
                )

            # Write only the current batch
            writer.write_table(table)

            total_rows += len(chunk)

            print(
                f"Batch {chunk_number} completed | "
                f"Rows processed: {total_rows:,}"
            )

    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise ValueError(f"No records found in {filename}")

    # Replace old output only after successful processing
    os.replace(temp_path, output_path)

    output_size = output_path.stat().st_size / (1024 ** 2)

    print("\nProcessing completed!")
    print(f"Total rows: {total_rows:,}")
    print(f"Output: {output_path}")
    print(f"Parquet size: {output_size:.2f} MB")

    return total_rows


def main():

    total = 0

    for filename in FILES:
        total += process_file(filename)

    print("\nALL PRODUCT PROPERTIES PROCESSED")
    print(f"Total records: {total:,}")


if __name__ == "__main__":
    main()
