
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, save_npz

from app.db.database import engine


ARTIFACT_DIR = Path("/app/models/artifacts")
BATCH_SIZE = 100_000

TRAIN_TABLE = "retailrocket_als_train"
VALIDATION_TABLE = "retailrocket_als_validation"

TRAIN_FILE = ARTIFACT_DIR / "als_validation_train_matrix.npz"
VALIDATION_FILE = ARTIFACT_DIR / "als_validation_matrix.npz"

VISITOR_FILE = ARTIFACT_DIR / "als_validation_visitor_ids.npy"
ITEM_FILE = ARTIFACT_DIR / "als_validation_item_ids.npy"

METADATA_FILE = ARTIFACT_DIR / "als_validation_metadata.json"


def fetch_ids(connection, query, count):

    result = connection.exec_driver_sql(query).yield_per(BATCH_SIZE)

    ids = np.fromiter(
        (int(row[0]) for row in result),
        dtype=np.int64,
        count=count
    )

    if len(ids) != count:
        raise ValueError("ID count mismatch")

    return ids


def build_matrix(connection, query, pair_count, visitor_ids, item_ids):

    row_indices = np.empty(pair_count, dtype=np.int32)
    column_indices = np.empty(pair_count, dtype=np.int32)
    values = np.empty(pair_count, dtype=np.float32)

    result = connection.exec_driver_sql(query).yield_per(BATCH_SIZE)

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

        row_positions = np.searchsorted(visitor_ids, visitors)
        column_positions = np.searchsorted(item_ids, items)

        if np.any(row_positions >= len(visitor_ids)):
            raise ValueError("Unknown visitor ID found")

        if np.any(column_positions >= len(item_ids)):
            raise ValueError("Unknown item ID found")

        if not np.array_equal(visitor_ids[row_positions], visitors):
            raise ValueError("Unknown visitor ID found")

        if not np.array_equal(item_ids[column_positions], items):
            raise ValueError("Unknown item ID found")

        row_indices[position:end] = row_positions
        column_indices[position:end] = column_positions
        values[position:end] = scores

        position = end

        print(f"Processed {position:,} / {pair_count:,} pairs")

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

    print("BUILDING ALS VALIDATION MATRICES")

    with engine.connect() as connection:

        connection.exec_driver_sql("""
            CREATE INDEX IF NOT EXISTS idx_als_validation_item
            ON retailrocket_als_validation(item_id)
        """)

        connection.exec_driver_sql(
            f"ANALYZE {TRAIN_TABLE}"
        )

        connection.exec_driver_sql(
            f"ANALYZE {VALIDATION_TABLE}"
        )

        train_pairs = connection.exec_driver_sql(
            f"SELECT COUNT(*) FROM {TRAIN_TABLE}"
        ).scalar_one()

        visitor_count = connection.exec_driver_sql(
            f"SELECT COUNT(DISTINCT visitor_id) FROM {TRAIN_TABLE}"
        ).scalar_one()

        item_count = connection.exec_driver_sql(
            f"SELECT COUNT(DISTINCT item_id) FROM {TRAIN_TABLE}"
        ).scalar_one()

        if not train_pairs:
            raise ValueError("Training table is empty")

        print("\nLoading training ID mappings...")

        visitor_ids = fetch_ids(
            connection,
            f"""
            SELECT DISTINCT visitor_id
            FROM {TRAIN_TABLE}
            ORDER BY visitor_id
            """,
            visitor_count
        )

        item_ids = fetch_ids(
            connection,
            f"""
            SELECT DISTINCT item_id
            FROM {TRAIN_TABLE}
            ORDER BY item_id
            """,
            item_count
        )

        print("Training visitors:", f"{visitor_count:,}")
        print("Training products:", f"{item_count:,}")
        print("Training pairs:", f"{train_pairs:,}")

        # Only validation interactions with known visitors,
        # known products, and unseen visitor-product pairs.
        eligible_query = f"""
            SELECT COUNT(*)
            FROM {VALIDATION_TABLE} v
            WHERE EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.visitor_id = v.visitor_id
            )
            AND EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.item_id = v.item_id
            )
            AND NOT EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.visitor_id = v.visitor_id
                  AND t.item_id = v.item_id
            )
        """

        eligible_pairs = connection.exec_driver_sql(
            eligible_query
        ).scalar_one()

        evaluation_users = connection.exec_driver_sql(f"""
            SELECT COUNT(DISTINCT v.visitor_id)
            FROM {VALIDATION_TABLE} v
            WHERE EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.visitor_id = v.visitor_id
            )
            AND EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.item_id = v.item_id
            )
            AND NOT EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.visitor_id = v.visitor_id
                  AND t.item_id = v.item_id
            )
        """).scalar_one()

        print("\nVALIDATION ELIGIBILITY")
        print("Eligible unseen pairs:", f"{eligible_pairs:,}")
        print("Evaluation visitors:", f"{evaluation_users:,}")

        if not eligible_pairs:
            raise ValueError("No eligible validation interactions")

        print("\nBUILDING TRAINING MATRIX")

        train_matrix = build_matrix(
            connection,
            f"""
            SELECT visitor_id, item_id, confidence
            FROM {TRAIN_TABLE}
            """,
            train_pairs,
            visitor_ids,
            item_ids
        )

        print("\nBUILDING VALIDATION MATRIX")

        validation_matrix = build_matrix(
            connection,
            f"""
            SELECT
                v.visitor_id,
                v.item_id,
                v.confidence
            FROM {VALIDATION_TABLE} v
            WHERE EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.visitor_id = v.visitor_id
            )
            AND EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.item_id = v.item_id
            )
            AND NOT EXISTS (
                SELECT 1 FROM {TRAIN_TABLE} t
                WHERE t.visitor_id = v.visitor_id
                  AND t.item_id = v.item_id
            )
            """,
            eligible_pairs,
            visitor_ids,
            item_ids
        )

    print("\nSAVING VALIDATION ARTIFACTS")

    temp_train = ARTIFACT_DIR / "als_validation_train_matrix.tmp.npz"
    temp_validation = ARTIFACT_DIR / "als_validation_matrix.tmp.npz"
    temp_visitors = ARTIFACT_DIR / "als_validation_visitor_ids.tmp.npy"
    temp_items = ARTIFACT_DIR / "als_validation_item_ids.tmp.npy"
    temp_metadata = ARTIFACT_DIR / "als_validation_metadata.tmp.json"

    save_npz(temp_train, train_matrix, compressed=True)
    save_npz(temp_validation, validation_matrix, compressed=True)

    np.save(temp_visitors, visitor_ids, allow_pickle=False)
    np.save(temp_items, item_ids, allow_pickle=False)

    metadata = {
        "training_matrix_shape": list(train_matrix.shape),
        "validation_matrix_shape": list(validation_matrix.shape),
        "training_pairs": int(train_matrix.nnz),
        "eligible_validation_pairs": int(validation_matrix.nnz),
        "evaluation_visitors": int(evaluation_users),
        "training_visitors": int(len(visitor_ids)),
        "training_products": int(len(item_ids)),
        "dtype": "float32",
        "split": "chronological_70_10_validation"
    }

    with open(temp_metadata, "w") as file:
        json.dump(metadata, file, indent=4)

    os.replace(temp_train, TRAIN_FILE)
    os.replace(temp_validation, VALIDATION_FILE)
    os.replace(temp_visitors, VISITOR_FILE)
    os.replace(temp_items, ITEM_FILE)
    os.replace(temp_metadata, METADATA_FILE)

    print("\nALS VALIDATION MATRICES CREATED")
    print("Training matrix:", train_matrix.shape)
    print("Training interactions:", train_matrix.nnz)
    print("Validation matrix:", validation_matrix.shape)
    print("Validation interactions:", validation_matrix.nnz)
    print("Evaluation visitors:", evaluation_users)
    print("Artifacts:", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
