
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz


ARTIFACT_DIR = Path("/app/models/artifacts")

MATRIX_FILE = ARTIFACT_DIR / "content_product_matrix.npz"
IDS_FILE = ARTIFACT_DIR / "content_product_ids.npy"


@lru_cache(maxsize=1)
def load_content_artifacts():

    if not MATRIX_FILE.exists():
        raise FileNotFoundError(
            "Content matrix not found. Build it first."
        )

    if not IDS_FILE.exists():
        raise FileNotFoundError(
            "Product ID mapping not found."
        )

    matrix = load_npz(MATRIX_FILE).tocsr()

    item_ids = np.load(
        IDS_FILE,
        allow_pickle=False
    )

    if matrix.shape[0] != len(item_ids):
        raise ValueError(
            "Matrix rows and product IDs do not match."
        )

    if len(np.unique(item_ids)) != len(item_ids):
        raise ValueError("Duplicate product IDs found.")

    # Map original Retailrocket ID to matrix row
    item_to_index = {
        int(item_id): index
        for index, item_id in enumerate(item_ids)
    }

    return matrix, item_ids, item_to_index


def get_similar_products(item_id: int, limit: int = 10):

    matrix, item_ids, item_to_index = load_content_artifacts()

    if item_id not in item_to_index:
        return None

    # Find the requested product's matrix row
    row_index = item_to_index[item_id]

    query_vector = matrix.getrow(row_index)

    # Calculate cosine similarity against all products
    similarity_scores = (
        matrix @ query_vector.T
    ).toarray().ravel()

    # Exclude the requested product itself
    similarity_scores[row_index] = -1.0

    # Keep products with positive similarity
    candidates = np.flatnonzero(
        similarity_scores > 0
    )

    if len(candidates) == 0:
        return []

    # Select the highest-scoring products
    top_count = min(limit, len(candidates))

    candidate_scores = similarity_scores[candidates]

    selected_positions = np.argpartition(
        candidate_scores,
        -top_count
    )[-top_count:]

    selected_candidates = candidates[selected_positions]

    # Sort by descending similarity
    order = np.lexsort((
        item_ids[selected_candidates],
        -similarity_scores[selected_candidates]
    ))

    top_indices = selected_candidates[order]

    return [
        {
            "item_id": int(item_ids[index]),
            "similarity_score": round(
                float(similarity_scores[index]),
                4
            )
        }
        for index in top_indices
    ]
