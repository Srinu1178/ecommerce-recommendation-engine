
from pathlib import Path
import json

import duckdb
import numpy as np
from scipy.sparse import vstack, save_npz
from sklearn.feature_extraction.text import HashingVectorizer

DATA_DIR = Path("/app/data/processed")
ARTIFACT_DIR = Path("/app/models/artifacts")

INPUT_FILE = DATA_DIR / "validation_historical_product_documents.parquet"

MATRIX_FILE = ARTIFACT_DIR / "validation_historical_content_product_matrix.npz"
IDS_FILE = ARTIFACT_DIR / "validation_historical_content_product_ids.npy"
METADATA_FILE = ARTIFACT_DIR / "validation_historical_content_matrix_metadata.json"

BATCH_SIZE = 20000
N_FEATURES = 2**22
TRAINING_CUTOFF = 1438968232766


def main():

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    print("BUILDING VALIDATION HISTORICAL CONTENT MATRIX")

    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 2")

    vectorizer = HashingVectorizer(
        n_features=N_FEATURES,
        alternate_sign=False,
        norm="l2",
        dtype=np.float32
    )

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

    for batch in reader:

        ids = batch.column("item_id").to_numpy()
        documents = batch.column("feature_text").to_pylist()

        batch_matrix = vectorizer.transform(documents)

        matrix_batches.append(batch_matrix)
        product_ids.extend(ids.tolist())

        total_rows += len(ids)
        print(f"Processed {total_rows:,} products")

    if not matrix_batches:
        raise RuntimeError("No product documents processed.")

    final_matrix = vstack(
        matrix_batches,
        format="csr",
        dtype=np.float32
    )

    final_ids = np.asarray(product_ids, dtype=np.int64)

    if final_matrix.shape[0] != len(final_ids):
        raise RuntimeError("Matrix rows and product IDs do not match.")

    if len(np.unique(final_ids)) != len(final_ids):
        raise RuntimeError("Duplicate product IDs detected.")

    save_npz(MATRIX_FILE, final_matrix)
    np.save(IDS_FILE, final_ids)

    metadata = {
        "algorithm": "HashingVectorizer",
        "data_source": INPUT_FILE.name,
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

    print("\nVALIDATION CONTENT MATRIX COMPLETED")
    print("Products:", len(final_ids))
    print("Matrix shape:", final_matrix.shape)
    print("Non-zero values:", final_matrix.nnz)
    print("Matrix size (MB):", round(
        MATRIX_FILE.stat().st_size / (1024 * 1024), 2
    ))
    print("Matrix:", MATRIX_FILE)
    print("IDs:", IDS_FILE)
    print("Metadata:", METADATA_FILE)

    con.close()


if __name__ == "__main__":
    main()
