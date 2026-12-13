
from pathlib import Path
import json
import os

import numpy as np
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import TfidfTransformer

ARTIFACTS_DIR = Path("/app/models/artifacts")

INPUT_MATRIX = (
    ARTIFACTS_DIR /
    "validation_historical_content_product_matrix.npz"
)

OUTPUT_MATRIX = (
    ARTIFACTS_DIR /
    "validation_historical_tfidf_content_product_matrix.npz"
)

INPUT_IDS = (
    ARTIFACTS_DIR /
    "validation_historical_content_product_ids.npy"
)

OUTPUT_METADATA = (
    ARTIFACTS_DIR /
    "validation_historical_tfidf_content_matrix_metadata.json"
)

print("BUILDING VALIDATION HISTORICAL TF-IDF MATRIX")

if not INPUT_MATRIX.exists():
    raise FileNotFoundError(INPUT_MATRIX)

if not INPUT_IDS.exists():
    raise FileNotFoundError(INPUT_IDS)

print("\n1. Loading validation content matrix...")

matrix = load_npz(INPUT_MATRIX).tocsr()

print("Shape:", matrix.shape)
print("Non-zero values:", matrix.nnz)

print("\n2. Applying TF-IDF weighting...")

transformer = TfidfTransformer(
    norm="l2",
    use_idf=True,
    smooth_idf=True,
    sublinear_tf=True
)

tfidf_matrix = transformer.fit_transform(matrix).tocsr()

print("\n3. Saving validation TF-IDF matrix...")

save_npz(OUTPUT_MATRIX, tfidf_matrix)

product_ids = np.load(INPUT_IDS)

if tfidf_matrix.shape[0] != len(product_ids):
    raise RuntimeError("TF-IDF matrix and product IDs do not match.")

metadata = {
    "algorithm": "TF-IDF Content-Based Filtering",
    "input_matrix": INPUT_MATRIX.name,
    "training_cutoff_timestamp_ms": 1438968232766,
    "products": int(tfidf_matrix.shape[0]),
    "features": int(tfidf_matrix.shape[1]),
    "non_zero_values": int(tfidf_matrix.nnz),
    "dtype": str(tfidf_matrix.dtype),
    "normalization": "L2",
    "sublinear_tf": True,
    "product_ids_file": INPUT_IDS.name
}

with open(OUTPUT_METADATA, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\nVALIDATION TF-IDF MATRIX COMPLETED")
print("Products:", len(product_ids))
print("Matrix shape:", tfidf_matrix.shape)
print("Non-zero values:", tfidf_matrix.nnz)

print(
    "Matrix size (MB):",
    round(OUTPUT_MATRIX.stat().st_size / (1024 * 1024), 2)
)

print("Saved:", OUTPUT_MATRIX)
print("Metadata:", OUTPUT_METADATA)

print("\nALL VALIDATION TF-IDF ARTIFACTS SAVED")
