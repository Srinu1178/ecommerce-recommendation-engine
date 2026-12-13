
from pathlib import Path
import json

import duckdb
import numpy as np
from scipy.sparse import vstack, save_npz
from sklearn.feature_extraction.text import HashingVectorizer


# ---------------------------------
# 1. FILE PATHS AND CONFIGURATION
# ---------------------------------

DATA_DIR = Path("/app/data/processed")
ARTIFACT_DIR = Path("/app/models/artifacts")

INPUT_FILE = DATA_DIR / "historical_product_documents.parquet"

MATRIX_FILE = ARTIFACT_DIR / "historical_content_product_matrix.npz"
IDS_FILE = ARTIFACT_DIR / "historical_content_product_ids.npy"
METADATA_FILE = ARTIFACT_DIR / "historical_content_matrix_metadata.json"

BATCH_SIZE = 20000
N_FEATURES = 2**22

TRAINING_CUTOFF = 1440160551107


def main():

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Historical documents not found: {INPUT_FILE}"
        )

    print("BUILDING HISTORICAL CONTENT MATRIX")

    # ---------------------------------
    # 2. CONNECT TO DUCKDB
    # ---------------------------------

    con = duckdb.connect()

    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 2")

    # ---------------------------------
    # 3. INITIALIZE VECTORIZER
    # ---------------------------------

    vectorizer = HashingVectorizer(
        n_features=N_FEATURES,
        alternate_sign=False,
        norm="l2",
        dtype=np.float32
    )

    # ---------------------------------
    # 4. READ PRODUCT DOCUMENTS
    # ---------------------------------

    query = f"""
        SELECT item_id, feature_text
        FROM read_parquet('{INPUT_FILE.as_posix()}')
        ORDER BY item_id
    """

    reader = con.execute(query).to_arrow_reader(
        batch_size=BATCH_SIZE
    )

    matrix_batches = []
    product_ids = []

    total_rows = 0

    # ---------------------------------
    # 5. PROCESS IN BATCHES
    # ---------------------------------

    for batch in reader:

        ids = batch.column("item_id").to_numpy()

        documents = batch.column("feature_text").to_pylist()

        batch_matrix = vectorizer.transform(documents)

        matrix_batches.append(batch_matrix)

        product_ids.extend(ids.tolist())

        total_rows += len(ids)

        print(f"Processed {total_rows:,} products")

    if not matrix_batches:
        raise RuntimeError("No product documents were processed.")

    # ---------------------------------
    # 6. COMBINE SPARSE MATRICES
    # ---------------------------------

    final_matrix = vstack(
        matrix_batches,
        format="csr",
        dtype=np.float32
    )

    final_ids = np.asarray(
        product_ids,
        dtype=np.int64
    )

    if final_matrix.shape[0] != len(final_ids):
        raise RuntimeError(
            "Matrix rows and product IDs do not match."
        )

    if len(np.unique(final_ids)) != len(final_ids):
        raise RuntimeError("Duplicate product IDs detected.")

    # ---------------------------------
    # 7. SAVE MATRIX AND PRODUCT IDS
    # ---------------------------------

    save_npz(MATRIX_FILE, final_matrix)

    np.save(IDS_FILE, final_ids)

    # ---------------------------------
    # 8. SAVE METADATA
    # ---------------------------------

    metadata = {
        "algorithm": "HashingVectorizer",
        "data_source": "historical_product_documents.parquet",
        "training_cutoff_timestamp_ms": TRAINING_CUTOFF,
        "number_of_products": int(final_matrix.shape[0]),
        "number_of_features": N_FEATURES,
        "matrix_shape": list(final_matrix.shape),
        "non_zero_values": int(final_matrix.nnz),
        "dtype": str(final_matrix.dtype),
        "normalization": "l2",
        "alternate_sign": False,
        "batch_size": BATCH_SIZE,
        "product_ids_file": IDS_FILE.name
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=4)
    )

    # ---------------------------------
    # 9. FINAL VALIDATION
    # ---------------------------------

    print("\nHISTORICAL CONTENT MATRIX COMPLETED")
    print("=" * 45)

    print("Products:", len(final_ids))
    print("Matrix shape:", final_matrix.shape)
    print("Non-zero values:", final_matrix.nnz)

    print(
        "Matrix file size (MB):",
        round(MATRIX_FILE.stat().st_size / (1024 * 1024), 2)
    )

    print("Matrix file:", MATRIX_FILE)
    print("Product IDs file:", IDS_FILE)
    print("Metadata file:", METADATA_FILE)

    print("\nALL ARTIFACTS SAVED SUCCESSFULLY")

    con.close()


if __name__ == "__main__":
    main()
