
from functools import lru_cache
from pathlib import Path

import numpy as np

from scipy.sparse import load_npz
from implicit.cpu.als import AlternatingLeastSquares


ARTIFACT_DIR = Path("/app/models/artifacts")

MODEL_FILE = ARTIFACT_DIR / "als_retailrocket_model.npz"

MATRIX_FILE = ARTIFACT_DIR / "retailrocket_user_item_matrix.npz"

VISITOR_FILE = ARTIFACT_DIR / "retailrocket_visitor_ids.npy"

ITEM_FILE = ARTIFACT_DIR / "retailrocket_item_ids.npy"


@lru_cache(maxsize=1)
def load_als_artifacts():

    required_files = [
        MODEL_FILE,
        MATRIX_FILE,
        VISITOR_FILE,
        ITEM_FILE
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(file)

    # Load trained ALS model
    model = AlternatingLeastSquares.load(
        str(MODEL_FILE)
    )

    # Load original interaction matrix
    matrix = load_npz(
        MATRIX_FILE
    ).tocsr()

    # Load original Retailrocket IDs
    visitor_ids = np.load(
        VISITOR_FILE,
        allow_pickle=False
    )

    item_ids = np.load(
        ITEM_FILE,
        allow_pickle=False
    )

    if matrix.shape != (
        len(visitor_ids),
        len(item_ids)
    ):
        raise ValueError("ALS matrix mapping mismatch")

    if model.user_factors.shape[0] != len(visitor_ids):
        raise ValueError("ALS visitor mapping mismatch")

    if model.item_factors.shape[0] != len(item_ids):
        raise ValueError("ALS product mapping mismatch")

    visitor_to_index = {
        int(visitor_id): index
        for index, visitor_id in enumerate(visitor_ids)
    }

    return (
        model,
        matrix,
        visitor_ids,
        item_ids,
        visitor_to_index
    )


def get_als_recommendations(
    visitor_id: int,
    limit: int = 10
):

    (
        model,
        matrix,
        visitor_ids,
        item_ids,
        visitor_to_index
    ) = load_als_artifacts()

    # Check whether visitor exists
    if visitor_id not in visitor_to_index:
        return None

    user_index = visitor_to_index[visitor_id]

    user_history = matrix.getrow(user_index)

    # Generate recommendations
    recommended_indices, scores = model.recommend(
        user_index,
        user_history,
        N=limit,
        filter_already_liked_items=True
    )

    results = []

    for index, score in zip(
        recommended_indices,
        scores
    ):
        results.append({
            "visitor_id": int(visitor_id),
            "item_id": int(item_ids[index]),
            "recommendation_score": round(
                float(score),
                4
            )
        })

    return results
