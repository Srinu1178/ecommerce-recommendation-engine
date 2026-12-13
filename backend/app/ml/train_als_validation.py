
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.sparse import load_npz
from implicit.cpu.als import AlternatingLeastSquares


ARTIFACT_DIR = Path("/app/models/artifacts")

MATRIX_FILE = ARTIFACT_DIR / "als_validation_train_matrix.npz"
VISITOR_FILE = ARTIFACT_DIR / "als_validation_visitor_ids.npy"
ITEM_FILE = ARTIFACT_DIR / "als_validation_item_ids.npy"

MODEL_FILE = ARTIFACT_DIR / "als_validation_model.npz"
METADATA_FILE = ARTIFACT_DIR / "als_validation_model_metadata.json"


def main():

    for path in (MATRIX_FILE, VISITOR_FILE, ITEM_FILE):
        if not path.exists():
            raise FileNotFoundError(path)

    print("Loading validation training matrix...")

    train_matrix = load_npz(MATRIX_FILE).tocsr().astype(np.float32)

    visitor_ids = np.load(VISITOR_FILE, allow_pickle=False)
    item_ids = np.load(ITEM_FILE, allow_pickle=False)

    if train_matrix.shape != (len(visitor_ids), len(item_ids)):
        raise ValueError("Training matrix mapping mismatch")

    if train_matrix.nnz == 0:
        raise ValueError("Training matrix is empty")

    if not np.all(np.isfinite(train_matrix.data)):
        raise ValueError("Invalid matrix values")

    if np.any(train_matrix.data <= 0):
        raise ValueError("Confidence scores must be positive")

    print("\nVALIDATION TRAINING DATA")
    print("Visitors:", f"{len(visitor_ids):,}")
    print("Products:", f"{len(item_ids):,}")
    print("Interactions:", f"{train_matrix.nnz:,}")
    print("Matrix shape:", train_matrix.shape)

    model = AlternatingLeastSquares(
        factors=16,
        regularization=0.1,
        iterations=5,
        calculate_training_loss=False,
        num_threads=2,
        random_state=42,
        dtype=np.float32
    )

    print("\nStarting validation ALS training...")

    model.fit(train_matrix, show_progress=True)

    print("\nVALIDATION ALS TRAINING COMPLETED")
    print("User factors:", model.user_factors.shape)
    print("Item factors:", model.item_factors.shape)

    temp_model = ARTIFACT_DIR / "als_validation_model.tmp.npz"
    temp_metadata = ARTIFACT_DIR / "als_validation_model_metadata.tmp.json"

    model.save(str(temp_model))

    metadata = {
        "algorithm": "AlternatingLeastSquares",
        "library": "implicit",
        "library_version": "0.7.3",
        "training_data": "als_validation_train_matrix.npz",
        "factors": 16,
        "regularization": 0.1,
        "iterations": 5,
        "threads": 2,
        "random_state": 42,
        "training_matrix_shape": list(train_matrix.shape),
        "training_interactions": int(train_matrix.nnz),
        "purpose": "hybrid_weight_validation"
    }

    with open(temp_metadata, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    loaded_model = AlternatingLeastSquares.load(str(temp_model))

    if loaded_model.user_factors.shape[0] != len(visitor_ids):
        raise ValueError("Saved model visitor mapping mismatch")

    if loaded_model.item_factors.shape[0] != len(item_ids):
        raise ValueError("Saved model item mapping mismatch")

    os.replace(temp_model, MODEL_FILE)
    os.replace(temp_metadata, METADATA_FILE)

    print("\nVALIDATION MODEL VERIFICATION PASSED")
    print("Model:", MODEL_FILE)
    print("Metadata:", METADATA_FILE)
    print(
        "Model size:",
        f"{MODEL_FILE.stat().st_size / (1024 ** 2):.2f} MB"
    )


if __name__ == "__main__":
    main()
