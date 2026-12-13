
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scipy.sparse import vstack, save_npz

from sklearn.feature_extraction.text import HashingVectorizer


# Input
INPUT_FILE = Path(
    "/app/data/processed/product_feature_documents.parquet"
)

# Output
ARTIFACT_DIR = Path("/app/models/artifacts")

MATRIX_FILE = ARTIFACT_DIR / "content_product_matrix.npz"
IDS_FILE = ARTIFACT_DIR / "content_product_ids.npy"
METADATA_FILE = ARTIFACT_DIR / "content_product_matrix_metadata.json"

# Temporary outputs
TEMP_MATRIX_FILE = ARTIFACT_DIR / "content_product_matrix.tmp.npz"
TEMP_IDS_FILE = ARTIFACT_DIR / "content_product_ids.tmp.npy"
TEMP_METADATA_FILE = ARTIFACT_DIR / "content_product_matrix_metadata.tmp.json"

BATCH_SIZE = 20_000
N_FEATURES = 2 ** 22


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    ARTIFACT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    parquet_file = pq.ParquetFile(INPUT_FILE)

    vectorizer = HashingVectorizer(
        n_features=N_FEATURES,
        alternate_sign=False,
        norm="l2",
        dtype=np.float32,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b"
    )

    matrix_chunks = []
    item_id_chunks = []

    total_rows = 0

    print("BUILDING CONTENT-BASED PRODUCT MATRIX")
    print("Input products:", f"{parquet_file.metadata.num_rows:,}")
    print("Feature dimensions:", N_FEATURES)

    # Read Parquet in batches
    for batch_number, batch in enumerate(
        parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["item_id", "feature_text"]
        ),
        start=1
    ):

        # Extract original product IDs
        item_ids = batch.column("item_id").to_numpy(
            zero_copy_only=False
        )

        # Extract feature documents
        texts = [
            text if text is not None else ""
            for text in batch.column("feature_text").to_pylist()
        ]

        # Convert text into numerical sparse vectors
        batch_matrix = vectorizer.transform(texts)

        matrix_chunks.append(batch_matrix)
        item_id_chunks.append(
            item_ids.astype(np.int64, copy=False)
        )

        total_rows += len(item_ids)

        print(
            f"Batch {batch_number} completed | "
            f"Products processed: {total_rows:,}"
        )

    if not matrix_chunks:
        raise ValueError("No product features found")

    print("\nCombining sparse matrix batches...")

    # Combine batches into one CSR matrix
    matrix = vstack(
        matrix_chunks,
        format="csr",
        dtype=np.float32
    )

    item_ids = np.concatenate(item_id_chunks)

    # Ensure each product has exactly one matrix row
    if len(item_ids) != matrix.shape[0]:
        raise ValueError("Product ID and matrix row mismatch")

    if len(np.unique(item_ids)) != len(item_ids):
        raise ValueError("Duplicate product IDs found")

    if matrix.shape[0] != parquet_file.metadata.num_rows:
        raise ValueError("Product count mismatch")

    if matrix.nnz == 0:
        raise ValueError("Generated matrix contains no features")

    # Save sparse matrix and matching product IDs
    print("\nSaving matrix artifacts...")

    save_npz(
        TEMP_MATRIX_FILE,
        matrix,
        compressed=True
    )

    np.save(
        TEMP_IDS_FILE,
        item_ids,
        allow_pickle=False
    )

    metadata = {
        "algorithm": "HashingVectorizer",
        "number_of_products": int(matrix.shape[0]),
        "number_of_features": int(matrix.shape[1]),
        "matrix_shape": list(matrix.shape),
        "non_zero_values": int(matrix.nnz),
        "dtype": str(matrix.dtype),
        "normalization": "l2",
        "alternate_sign": False,
        "batch_size": BATCH_SIZE,
        "product_ids_file": IDS_FILE.name
    }

    with open(TEMP_METADATA_FILE, "w") as file:
        json.dump(metadata, file, indent=4)

    # Replace final artifacts only after successful generation
    os.replace(TEMP_MATRIX_FILE, MATRIX_FILE)
    os.replace(TEMP_IDS_FILE, IDS_FILE)
    os.replace(TEMP_METADATA_FILE, METADATA_FILE)

    print("\nCONTENT MATRIX CREATED SUCCESSFULLY")
    print("Matrix shape:", matrix.shape)
    print("Products:", len(item_ids))
    print("Non-zero values:", matrix.nnz)
    print(
        "Matrix file size:",
        f"{MATRIX_FILE.stat().st_size / (1024 ** 2):.2f} MB"
    )
    print("Matrix file:", MATRIX_FILE)
    print("Product IDs:", IDS_FILE)
    print("Metadata:", METADATA_FILE)


if __name__ == "__main__":
    main()
