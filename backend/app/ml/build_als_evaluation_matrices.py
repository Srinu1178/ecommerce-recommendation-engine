
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, save_npz

from app.db.database import engine


ARTIFACT_DIR = Path("/app/models/artifacts")

BATCH_SIZE = 100_000

TRAIN_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_FILE = ARTIFACT_DIR / "als_test_matrix.npz"

VISITOR_FILE = ARTIFACT_DIR / "als_train_visitor_ids.npy"
ITEM_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

METADATA_FILE = ARTIFACT_DIR / "als_evaluation_metadata.json"


def fetch_ids(connection, query, count):

    result = connection.exec_driver_sql(query).yield_per(
        BATCH_SIZE
    )

    ids = np.fromiter(
        (int(row[0]) for row in result),
        dtype=np.int64,
        count=count
    )

    if len(ids) != count:
        raise ValueError("ID count mismatch")

    return ids


def build_matrix(connection, query, pair_count,
                 visitor_ids, item_ids):

    row_indices = np.empty(pair_count, dtype=np.int32)
    column_indices = np.empty(pair_count, dtype=np.int32)
    values = np.empty(pair_count, dtype=np.float32)

    result = connection.exec_driver_sql(query).yield_per(
        BATCH_SIZE
    )

    position = 0

    while True:

        batch = result.fetchmany(BATCH_SIZE)

        if not batch:
            break

        size = len(batch)
        end = position + size

        visitors = np.fromiter(
            (int(row[0]) for row in batch),
            dtype=np.int64,
            count=size
        )

        items = np.fromiter(
            (int(row[1]) for row in batch),
            dtype=np.int64,
            count=size
        )

        scores = np.fromiter(
            (float(row[2]) for row in batch),
            dtype=np.float32,
            count=size
        )

        row_positions = np.searchsorted(
            visitor_ids, visitors
        )

        column_positions = np.searchsorted(
            item_ids, items
        )

        # Check that all IDs belong to training mappings
        if not np.array_equal(
            visitor_ids[row_positions], visitors
        ):
            raise ValueError("Unknown visitor ID found")

        if not np.array_equal(
            item_ids[column_positions], items
        ):
            raise ValueError("Unknown item ID found")

        row_indices[position:end] = row_positions
        column_indices[position:end] = column_positions
        values[position:end] = scores

        position = end

        print(
            f"Processed {position:,} / {pair_count:,} pairs"
        )

    if position != pair_count:
        raise ValueError("Interaction count mismatch")

    matrix = coo_matrix(
        (values, (row_indices, column_indices)),
        shape=(len(visitor_ids), len(item_ids)),
        dtype=np.float32
    ).tocsr()

    matrix.sum_duplicates()
    matrix.sort_indices()

    if matrix.nnz != pair_count:
        raise ValueError("Unexpected duplicate matrix entries")

    return matrix


def main():

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print("BUILDING ALS TRAIN AND TEST MATRICES")

    with engine.connect() as connection:

        # Create an item index for efficient overlap checks
        connection.exec_driver_sql("""
            CREATE INDEX IF NOT EXISTS idx_als_train_item
            ON retailrocket_als_train(item_id)
        """)

        connection.exec_driver_sql("""
            ANALYZE retailrocket_als_train
        """)

        # 1. Training statistics
        train_pairs = connection.exec_driver_sql(
            "SELECT COUNT(*) FROM retailrocket_als_train"
        ).scalar_one()

        visitor_count = connection.exec_driver_sql(
            "SELECT COUNT(DISTINCT visitor_id) "
            "FROM retailrocket_als_train"
        ).scalar_one()

        item_count = connection.exec_driver_sql(
            "SELECT COUNT(DISTINCT item_id) "
            "FROM retailrocket_als_train"
        ).scalar_one()

        if not train_pairs:
            raise ValueError("Training table is empty")

        print("\nLoading training ID mappings...")

        visitor_ids = fetch_ids(
            connection,
            """
            SELECT DISTINCT visitor_id
            FROM retailrocket_als_train
            ORDER BY visitor_id
            """,
            visitor_count
        )

        item_ids = fetch_ids(
            connection,
            """
            SELECT DISTINCT item_id
            FROM retailrocket_als_train
            ORDER BY item_id
            """,
            item_count
        )

        print("Training visitors:", f"{visitor_count:,}")
        print("Training products:", f"{item_count:,}")
        print("Training pairs:", f"{train_pairs:,}")

        # 2. Independent visitor/product overlap counts
        known_visitors = connection.exec_driver_sql("""
            SELECT COUNT(DISTINCT t.visitor_id)
            FROM retailrocket_als_test t
            WHERE EXISTS (
                SELECT 1
                FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
            )
        """).scalar_one()

        known_items = connection.exec_driver_sql("""
            SELECT COUNT(DISTINCT t.item_id)
            FROM retailrocket_als_test t
            WHERE EXISTS (
                SELECT 1
                FROM retailrocket_als_train r
                WHERE r.item_id = t.item_id
            )
        """).scalar_one()

        both_known_pairs = connection.exec_driver_sql("""
            SELECT COUNT(*)
            FROM retailrocket_als_test t
            WHERE EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
            )
            AND EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.item_id = t.item_id
            )
        """).scalar_one()

        # 3. Exclude test items already seen by the same visitor
        eligible_test_pairs = connection.exec_driver_sql("""
            SELECT COUNT(*)
            FROM retailrocket_als_test t

            WHERE EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
            )

            AND EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.item_id = t.item_id
            )

            AND NOT EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
                  AND r.item_id = t.item_id
            )
        """).scalar_one()

        evaluation_users = connection.exec_driver_sql("""
            SELECT COUNT(DISTINCT t.visitor_id)
            FROM retailrocket_als_test t

            WHERE EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
            )

            AND EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.item_id = t.item_id
            )

            AND NOT EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
                  AND r.item_id = t.item_id
            )
        """).scalar_one()

        print("\nTEST DATA OVERLAP")
        print("Known visitors:", f"{known_visitors:,}")
        print("Known products:", f"{known_items:,}")
        print("Pairs with both IDs known:", f"{both_known_pairs:,}")
        print("Eligible unseen pairs:", f"{eligible_test_pairs:,}")
        print("Eligible evaluation visitors:", f"{evaluation_users:,}")

        if not eligible_test_pairs:
            raise ValueError(
                "No eligible test interactions for ALS evaluation"
            )

        # 4. Build training-only matrix
        print("\nBUILDING TRAIN MATRIX")

        train_query = """
            SELECT visitor_id, item_id, confidence
            FROM retailrocket_als_train
        """

        train_matrix = build_matrix(
            connection,
            train_query,
            train_pairs,
            visitor_ids,
            item_ids
        )

        # 5. Build aligned test matrix
        print("\nBUILDING ALIGNED TEST MATRIX")

        test_query = """
            SELECT
                t.visitor_id,
                t.item_id,
                t.confidence

            FROM retailrocket_als_test t

            WHERE EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
            )

            AND EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.item_id = t.item_id
            )

            AND NOT EXISTS (
                SELECT 1 FROM retailrocket_als_train r
                WHERE r.visitor_id = t.visitor_id
                  AND r.item_id = t.item_id
            )
        """

        test_matrix = build_matrix(
            connection,
            test_query,
            eligible_test_pairs,
            visitor_ids,
            item_ids
        )

    # 6. Save artifacts
    print("\nSAVING EVALUATION ARTIFACTS")

    temp_train = ARTIFACT_DIR / "als_train_matrix.tmp.npz"
    temp_test = ARTIFACT_DIR / "als_test_matrix.tmp.npz"
    temp_visitors = ARTIFACT_DIR / "als_train_visitor_ids.tmp.npy"
    temp_items = ARTIFACT_DIR / "als_train_item_ids.tmp.npy"
    temp_metadata = ARTIFACT_DIR / "als_evaluation_metadata.tmp.json"

    save_npz(temp_train, train_matrix, compressed=True)
    save_npz(temp_test, test_matrix, compressed=True)

    np.save(temp_visitors, visitor_ids, allow_pickle=False)
    np.save(temp_items, item_ids, allow_pickle=False)

    metadata = {
        "training_matrix_shape": list(train_matrix.shape),
        "test_matrix_shape": list(test_matrix.shape),
        "training_pairs": int(train_matrix.nnz),
        "eligible_test_pairs": int(test_matrix.nnz),
        "known_test_visitors": int(known_visitors),
        "known_test_products": int(known_items),
        "pairs_with_both_ids_known": int(both_known_pairs),
        "evaluation_visitors": int(evaluation_users),
        "dtype": "float32",
        "split": "chronological"
    }

    with open(temp_metadata, "w") as file:
        json.dump(metadata, file, indent=4)

    # Publish final files after all have been created
    os.replace(temp_train, TRAIN_FILE)
    os.replace(temp_test, TEST_FILE)
    os.replace(temp_visitors, VISITOR_FILE)
    os.replace(temp_items, ITEM_FILE)
    os.replace(temp_metadata, METADATA_FILE)

    print("\nALS EVALUATION MATRICES CREATED")
    print("Training matrix:", train_matrix.shape)
    print("Training non-zero values:", train_matrix.nnz)
    print("Testing matrix:", test_matrix.shape)
    print("Testing non-zero values:", test_matrix.nnz)
    print("Artifacts:", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
