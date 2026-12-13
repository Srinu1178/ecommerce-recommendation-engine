
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits


ARTIFACT_DIR = Path("/app/models/artifacts")

ALS_MODEL_FILE = ARTIFACT_DIR / "als_chrono_model.npz"
TRAIN_MATRIX_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TRAIN_VISITOR_IDS_FILE = ARTIFACT_DIR / "als_train_visitor_ids.npy"
TRAIN_ITEM_IDS_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

CONTENT_MATRIX_FILE = (
    ARTIFACT_DIR / "historical_tfidf_content_product_matrix.npz"
)
CONTENT_IDS_FILE = (
    ARTIFACT_DIR / "historical_content_product_ids.npy"
)

CANDIDATE_K = 100
RRF_CONSTANT = 60

ALS_WEIGHT = 0.5
CONTENT_WEIGHT = 1.0
POPULARITY_WEIGHT = 0.1


@lru_cache(maxsize=1)
def load_hybrid_artifacts():
    """Load and cache all production hybrid model artifacts."""

    required_files = [
        ALS_MODEL_FILE,
        TRAIN_MATRIX_FILE,
        TRAIN_VISITOR_IDS_FILE,
        TRAIN_ITEM_IDS_FILE,
        CONTENT_MATRIX_FILE,
        CONTENT_IDS_FILE,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required recommendation artifact not found: {file_path}"
            )

    train = load_npz(TRAIN_MATRIX_FILE).tocsr().astype(np.float32)

    visitor_ids = np.load(
        TRAIN_VISITOR_IDS_FILE,
        allow_pickle=False
    )

    item_ids = np.load(
        TRAIN_ITEM_IDS_FILE,
        allow_pickle=False
    )

    content = load_npz(CONTENT_MATRIX_FILE).tocsr().astype(np.float32)

    content_ids = np.load(
        CONTENT_IDS_FILE,
        allow_pickle=False
    )

    model = AlternatingLeastSquares.load(str(ALS_MODEL_FILE))

    # Validate ALS mappings.
    if train.shape[0] != len(visitor_ids):
        raise ValueError("ALS visitor ID mapping mismatch.")

    if train.shape[1] != len(item_ids):
        raise ValueError("ALS item ID mapping mismatch.")

    if model.user_factors.shape[0] != train.shape[0]:
        raise ValueError("ALS visitor factor mapping mismatch.")

    if model.item_factors.shape[0] != train.shape[1]:
        raise ValueError("ALS item factor mapping mismatch.")

    # Validate content mapping.
    if content.shape[0] != len(content_ids):
        raise ValueError("Content product ID mapping mismatch.")

    # Align content products with ALS training products.
    common_ids, train_cols, content_rows = np.intersect1d(
        item_ids,
        content_ids,
        return_indices=True
    )

    if len(common_ids) == 0:
        raise ValueError("No common products between ALS and content models.")

    aligned_train = train[:, train_cols].tocsr()
    aligned_content = content[content_rows].tocsr()

    # Popularity is calculated using training interactions only.
    popularity = np.asarray(train.sum(axis=0)).ravel()

    popularity_order = np.argsort(
        -popularity,
        kind="stable"
    )

    visitor_to_index = {
        int(visitor_id): index
        for index, visitor_id in enumerate(visitor_ids)
    }

    return {
        "model": model,
        "train": train,
        "item_ids": item_ids,
        "visitor_to_index": visitor_to_index,
        "aligned_train": aligned_train,
        "aligned_content": aligned_content,
        "train_cols": train_cols,
        "popularity_order": popularity_order,
    }


def get_top_content_candidates(scores, count):
    positive_positions = np.flatnonzero(scores > 0)

    if len(positive_positions) == 0:
        return []

    positive_scores = scores[positive_positions]
    candidate_count = min(count, len(positive_scores))

    selected = np.argpartition(
        -positive_scores,
        candidate_count - 1
    )[:candidate_count]

    selected_positions = positive_positions[selected]

    order = np.lexsort(
        (selected_positions, -scores[selected_positions])
    )

    return selected_positions[order].tolist()


def get_popularity_candidates(popularity_order, seen_items):
    recommendations = []

    for item_index in popularity_order:
        item_index = int(item_index)

        if item_index not in seen_items:
            recommendations.append(item_index)

        if len(recommendations) == CANDIDATE_K:
            break

    return recommendations


def reciprocal_rank_fusion(rankings, limit):
    weights = [
        ALS_WEIGHT,
        CONTENT_WEIGHT,
        POPULARITY_WEIGHT,
    ]

    fused_scores = {}

    for ranking, weight in zip(rankings, weights):
        for rank, item_index in enumerate(ranking, start=1):
            item_index = int(item_index)

            fused_scores[item_index] = (
                fused_scores.get(item_index, 0.0)
                + weight / (RRF_CONSTANT + rank)
            )

    ranked_items = sorted(
        fused_scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    return ranked_items[:limit]


def get_hybrid_recommendations(visitor_id: int, limit: int = 10):
    """
    Generate hybrid recommendations for a RetailRocket visitor ID.

    Returns None if the visitor is not present in the ALS training data.
    """

    artifacts = load_hybrid_artifacts()

    visitor_index = artifacts["visitor_to_index"].get(int(visitor_id))

    if visitor_index is None:
        return None

    model = artifacts["model"]
    train = artifacts["train"]
    item_ids = artifacts["item_ids"]

    aligned_train = artifacts["aligned_train"]
    aligned_content = artifacts["aligned_content"]
    train_cols = artifacts["train_cols"]

    popularity_order = artifacts["popularity_order"]

    with threadpool_limits(limits=1, user_api="blas"):

        # 1. ALS candidates.
        als_item_indices, _ = model.recommend(
            visitor_index,
            train[visitor_index],
            N=CANDIDATE_K,
            filter_already_liked_items=True
        )

        seen_items = set(
            train.indices[
                train.indptr[visitor_index]:
                train.indptr[visitor_index + 1]
            ].tolist()
        )

        als_ranking = [
            int(item)
            for item in np.asarray(als_item_indices).reshape(-1)
            if int(item) not in seen_items
        ][:CANDIDATE_K]

        # 2. TF-IDF content candidates.
        user_profile = (
            aligned_train[visitor_index] @ aligned_content
        ).tocsr()

        content_scores = (
            aligned_content @ user_profile.T
        ).toarray().ravel()

        seen_common = aligned_train[visitor_index].indices
        content_scores[seen_common] = -1.0

        content_positions = get_top_content_candidates(
            content_scores,
            CANDIDATE_K
        )

        content_ranking = [
            int(train_cols[position])
            for position in content_positions
        ]

        # 3. Popularity candidates.
        popularity_ranking = get_popularity_candidates(
            popularity_order,
            seen_items
        )

        # 4. Weighted Reciprocal Rank Fusion.
        fused_recommendations = reciprocal_rank_fusion(
            [
                als_ranking,
                content_ranking,
                popularity_ranking,
            ],
            limit
        )

    return [
        {
            "visitor_id": int(visitor_id),
            "item_id": int(item_ids[item_index]),
            "recommendation_score": float(score),
        }
        for item_index, score in fused_recommendations
    ]
