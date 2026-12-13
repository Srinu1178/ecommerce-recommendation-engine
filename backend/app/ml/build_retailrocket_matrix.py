
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz

from app.db.database import engine


ARTIFACT_DIR = Path("/app/models/artifacts")

MATRIX_FILE = ARTIFACT_DIR / "retailrocket_user_item_matrix.npz"
VISITOR_FILE = ARTIFACT_DIR / "retailrocket_visitor_ids.npy"
ITEM_FILE = ARTIFACT_DIR / "retailrocket_item_ids.npy"
METADATA_FILE = ARTIFACT_DIR / "retailrocket_matrix_metadata.json"

TEMP_MATRIX = ARTIFACT_DIR / "retailrocket_user_item_matrix.tmp.npz"
TEMP_VISITOR = ARTIFACT_DIR / "retailrocket_visitor_ids.tmp.npy"
TEMP_ITEM = ARTIFACT_DIR / "retailrocket_item_ids.tmp.npy"
TEMP_METADATA = ARTIFACT_DIR / "retailrocket_matrix_metadata.tmp.json"

BATCH_SIZE = 100_000


def fetch_sorted_ids(connection, query, count):

    result = connection.exec_driver_sql(query).yield_per(BATCH_SIZE)

    ids = np.fromiter(
        (row[0] for row in result),
        dtype=np.int64,
        count=count
    )

    if len(ids) != count:
        raise ValueError("Distinct ID count mismatch")

    return ids


def main():

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("BUILDING RETAILROCKET USER-ITEM MATRIX")

    with engine.connect() as connection:

        # 1. Get table statistics
        pair_count = connection.exec_driver_sql(
            "SELECT COUNT(*) FROM retailrocket_interactions"
        ).scalar_one()

        visitor_count = connection.exec_driver_sql(
            "SELECT COUNT(DISTINCT visitor_id) "
            "FROM retailrocket_interactions"
        ).scalar_one()

        item_count = connection.exec_driver_sql(
            "SELECT COUNT(DISTINCT item_id) "
            "FROM retailrocket_interactions"
        ).scalar_one()

        if pair_count == 0:
            raise ValueError(
                "No visitor-product interactions found"
            )

        print("Visitor-product pairs:", f"{pair_count:,}")
        print("Unique visitors:", f"{visitor_count:,}")
        print("Unique products:", f"{item_count:,}")

        # 2. Fetch sorted original IDs
        visitor_ids = fetch_sorted_ids(
            connection,
            """
            SELECT DISTINCT visitor_id
            FROM retailrocket_interactions
            ORDER BY visitor_id
            """,
            visitor_count
        )

        item_ids = fetch_sorted_ids(
            connection,
            """
            SELECT DISTINCT item_id
            FROM retailrocket_interactions
            ORDER BY item_id
            """,
            item_count
        )

        # 3. Allocate compact numerical arrays
        row_indices = np.empty(
            pair_count,
            dtype=np.int32
        )

        column_indices = np.empty(
            pair_count,
            dtype=np.int32
        )

        confidence_values = np.empty(
            pair_count,
            dtype=np.float32
        )

        print("\nReading aggregated interactions in batches...")

        result = connection.exec_driver_sql(
            """
            SELECT visitor_id, item_id, confidence
            FROM retailrocket_interactions
            ORDER BY visitor_id, item_id
            """
        ).yield_per(BATCH_SIZE)

        position = 0

        while True:

            batch = result.fetchmany(BATCH_SIZE)

            if not batch:
                break

            end = position + len(batch)

            visitors = np.fromiter(
                (row[0] for row in batch),
                dtype=np.int64,
                count=len(batch)
            )

            items = np.fromiter(
                (row[1] for row in batch),
                dtype=np.int64,
                count=len(batch)
            )

            scores = np.fromiter(
                (row[2] for row in batch),
                dtype=np.float32,
                count=len(batch)
            )

            # Convert original IDs into matrix positions
            row_indices[position:end] = np.searchsorted(
                visitor_ids,
                visitors
            )

            column_indices[position:end] = np.searchsorted(
                item_ids,
                items
            )

            confidence_values[position:end] = scores

            position = end

            print(
                f"Processed {position:,} / {pair_count:,} pairs"
            )

        if position != pair_count:
            raise ValueError("Interaction record count mismatch")

        # 4. Build sparse CSR matrix
        print("\nCreating sparse CSR matrix...")

        matrix = csr_matrix(
            (
                confidence_values,
                (row_indices, column_indices)
            ),
            shape=(visitor_count, item_count),
            dtype=np.float32
        )

        matrix.sort_indices()

        if matrix.nnz != pair_count:
            raise ValueError(
                "Matrix non-zero count does not match interaction count"
            )

        # 5. Save artifacts
        print("Saving matrix artifacts...")

        save_npz(
            TEMP_MATRIX,
            matrix,
            compressed=True
        )

        np.save(
            TEMP_VISITOR,
            visitor_ids,
            allow_pickle=False
        )

        np.save(
            TEMP_ITEM,
            item_ids,
            allow_pickle=False
        )

        metadata = {
            "algorithm_input": "Implicit ALS",
            "matrix_type": "visitor_item_confidence",
            "rows": int(visitor_count),
            "columns": int(item_count),
            "interaction_pairs": int(pair_count),
            "non_zero_values": int(matrix.nnz),
            "shape": list(matrix.shape),
            "dtype": str(matrix.dtype),
            "visitor_ids_file": VISITOR_FILE.name,
            "item_ids_file": ITEM_FILE.name
        }

        with open(TEMP_METADATA, "w") as file:
            json.dump(metadata, file, indent=4)

        # Replace final artifacts after successful generation
        os.replace(TEMP_MATRIX, MATRIX_FILE)
        os.replace(TEMP_VISITOR, VISITOR_FILE)
        os.replace(TEMP_ITEM, ITEM_FILE)
        os.replace(TEMP_METADATA, METADATA_FILE)

        print("\nUSER-ITEM MATRIX CREATED SUCCESSFULLY")
        print("Matrix shape:", matrix.shape)
        print("Non-zero interactions:", matrix.nnz)
        print("Matrix density:", round(
            matrix.nnz / (matrix.shape[0] * matrix.shape[1]),
            8
        ))
        print("Matrix:", MATRIX_FILE)
        print("Visitor mapping:", VISITOR_FILE)
        print("Product mapping:", ITEM_FILE)
        print("Metadata:", METADATA_FILE)


if __name__ == "__main__":
    main()
