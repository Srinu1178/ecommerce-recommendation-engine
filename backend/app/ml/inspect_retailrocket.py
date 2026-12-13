
from pathlib import Path
from collections import Counter

import pandas as pd


DATA_DIR = Path("/app/data/raw")
CHUNK_SIZE = 100_000

FILES = [
    "events.csv",
    "item_properties_part1.csv",
    "item_properties_part2.csv",
    "category_tree.csv",
]


def inspect_csv(filename):

    path = DATA_DIR / filename

    if not path.exists():
        print(f"\nMISSING FILE: {filename}")
        return

    print(f"\n{'=' * 60}")
    print(f"FILE: {filename}")
    print(f"SIZE: {path.stat().st_size / (1024**2):.2f} MB")
    print("=" * 60)

    total_rows = 0
    missing_counts = Counter()
    event_counts = Counter()
    property_counts = Counter()

    min_timestamp = None
    max_timestamp = None
    transaction_rows = 0
    category_property_rows = 0
    root_categories = 0

    for chunk in pd.read_csv(
        path,
        chunksize=CHUNK_SIZE
    ):

        total_rows += len(chunk)

        # Count missing values
        for column, count in chunk.isna().sum().items():
            missing_counts[column] += int(count)

        # Inspect timestamps
        if "timestamp" in chunk.columns:

            timestamps = pd.to_numeric(
                chunk["timestamp"],
                errors="coerce"
            ).dropna()

            if not timestamps.empty:

                current_min = int(timestamps.min())
                current_max = int(timestamps.max())

                if min_timestamp is None:
                    min_timestamp = current_min

                if max_timestamp is None:
                    max_timestamp = current_max

                min_timestamp = min(
                    min_timestamp,
                    current_min
                )

                max_timestamp = max(
                    max_timestamp,
                    current_max
                )

        # Inspect customer events
        if "event" in chunk.columns:

            event_counts.update(
                chunk["event"].value_counts().to_dict()
            )

        if "transactionid" in chunk.columns:

            transaction_rows += int(
                chunk["transactionid"].notna().sum()
            )

        # Inspect product properties
        if "property" in chunk.columns:

            property_counts.update(
                chunk["property"].value_counts().to_dict()
            )

            category_property_rows += int(
                (chunk["property"] == "categoryid").sum()
            )

        # Inspect category hierarchy
        if "parentid" in chunk.columns:

            root_categories += int(
                chunk["parentid"].isna().sum()
            )

    print("TOTAL ROWS:", total_rows)

    print("\nMISSING VALUES:")
    for column, count in missing_counts.items():
        print(f"{column}: {count}")

    if event_counts:
        print("\nEVENT DISTRIBUTION:")
        for event, count in event_counts.items():
            print(f"{event}: {count}")

    if transaction_rows:
        print("\nROWS WITH TRANSACTION ID:", transaction_rows)

    if property_counts:
        print("\nTOP 15 PRODUCT PROPERTIES:")
        for prop, count in property_counts.most_common(15):
            print(f"{prop}: {count}")

        print(
            "\nCATEGORY PROPERTY ROWS:",
            category_property_rows
        )

    if min_timestamp is not None:

        print("\nTIMESTAMP RANGE:")

        print(
            "START:",
            pd.to_datetime(
                min_timestamp,
                unit="ms",
                utc=True
            )
        )

        print(
            "END:",
            pd.to_datetime(
                max_timestamp,
                unit="ms",
                utc=True
            )
        )

    if "category_tree" in filename:

        print(
            "\nROOT CATEGORIES:",
            root_categories
        )


def main():

    print("RETAILROCKET DATASET INSPECTION")
    print("Processing in batches of", CHUNK_SIZE)

    for filename in FILES:
        inspect_csv(filename)

    print("\nDATASET INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
