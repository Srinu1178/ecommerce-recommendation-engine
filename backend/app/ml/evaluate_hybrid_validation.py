
from pathlib import Path
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.sparse import load_npz
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits


# ---------------------------------------
# 1. CONFIGURATION
# ---------------------------------------

ARTIFACT_DIR = Path("/app/models/artifacts")

ALS_MODEL_FILE = ARTIFACT_DIR / "als_validation_model.npz"

TRAIN_MATRIX_FILE = (
    ARTIFACT_DIR / "als_validation_train_matrix.npz"
)

VALIDATION_MATRIX_FILE = (
    ARTIFACT_DIR / "als_validation_matrix.npz"
)

TRAIN_ITEM_IDS_FILE = (
    ARTIFACT_DIR / "als_validation_item_ids.npy"
)

CONTENT_MATRIX_FILE = (
    ARTIFACT_DIR /
    "validation_historical_tfidf_content_product_matrix.npz"
)

CONTENT_IDS_FILE = (
    ARTIFACT_DIR / "validation_historical_content_product_ids.npy"
)

REPORT_FILE = (
    ARTIFACT_DIR / "hybrid_validation_weight_tuning_results.json"
)

K = 10
CANDIDATE_K = 100
BATCH_SIZE = 4
RRF_CONSTANT = 60

# Nine configurations to compare.
WEIGHT_CONFIGS = [
    {"als": 0.1, "tfidf_content": 1.0, "popularity": 0.1},
    {"als": 0.25, "tfidf_content": 1.0, "popularity": 0.1},
    {"als": 0.5, "tfidf_content": 1.0, "popularity": 0.1},
    {"als": 0.1, "tfidf_content": 0.5, "popularity": 0.1},
    {"als": 0.1, "tfidf_content": 2.0, "popularity": 0.1},
    {"als": 0.1, "tfidf_content": 1.0, "popularity": 0.05},
    {"als": 0.1, "tfidf_content": 1.0, "popularity": 0.25},
    {"als": 0.25, "tfidf_content": 2.0, "popularity": 0.1},
    {"als": 0.5, "tfidf_content": 2.0, "popularity": 0.1}
]


# ---------------------------------------
# 2. CANDIDATE GENERATION
# ---------------------------------------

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


# ---------------------------------------
# 3. RECIPROCAL RANK FUSION
# ---------------------------------------

def reciprocal_rank_fusion(rankings, weights):

    fused_scores = {}

    ranking_weights = [
        weights["als"],
        weights["tfidf_content"],
        weights["popularity"]
    ]

    for ranking, weight in zip(rankings, ranking_weights):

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

    return [item for item, score in ranked_items[:K]]


# ---------------------------------------
# 4. METRIC CALCULATION
# ---------------------------------------

def calculate_metrics(recommendations, relevant):

    hits = [
        1 if item in relevant else 0
        for item in recommendations
    ]

    hit_count = sum(hits)

    precision = hit_count / K

    recall = (
        hit_count / len(relevant)
        if relevant else 0.0
    )

    average_precision = 0.0
    cumulative_hits = 0

    for rank, hit in enumerate(hits, start=1):

        if hit:
            cumulative_hits += 1
            average_precision += cumulative_hits / rank

    map_score = (
        average_precision / min(K, len(relevant))
        if relevant else 0.0
    )

    dcg = sum(
        hit / np.log2(rank + 1)
        for rank, hit in enumerate(hits, start=1)
    )

    ideal_hits = min(K, len(relevant))

    idcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = dcg / idcg if idcg else 0.0

    return precision, recall, map_score, ndcg


# ---------------------------------------
# 5. MAIN
# ---------------------------------------

def main():

    print("HYBRID VALIDATION WEIGHT TUNING")
    print("=" * 55)

    required_files = [
        ALS_MODEL_FILE,
        TRAIN_MATRIX_FILE,
        VALIDATION_MATRIX_FILE,
        TRAIN_ITEM_IDS_FILE,
        CONTENT_MATRIX_FILE,
        CONTENT_IDS_FILE
    ]

    for file_path in required_files:

        if not file_path.exists():
            raise FileNotFoundError(file_path)

    print("\n1. Loading validation artifacts...")

    train = load_npz(
        TRAIN_MATRIX_FILE
    ).tocsr().astype(np.float32)

    validation = load_npz(
        VALIDATION_MATRIX_FILE
    ).tocsr().astype(np.float32)

    train_item_ids = np.load(
        TRAIN_ITEM_IDS_FILE,
        allow_pickle=False
    )

    content = load_npz(
        CONTENT_MATRIX_FILE
    ).tocsr().astype(np.float32)

    content_ids = np.load(
        CONTENT_IDS_FILE,
        allow_pickle=False
    )

    model = AlternatingLeastSquares.load(
        str(ALS_MODEL_FILE)
    )

    # ---------------------------------------
    # 6. INPUT VALIDATION
    # ---------------------------------------

    if train.shape != validation.shape:
        raise ValueError(
            "Training and validation matrix shapes differ."
        )

    if train.shape[1] != len(train_item_ids):
        raise ValueError("ALS product mapping mismatch.")

    if content.shape[0] != len(content_ids):
        raise ValueError("Content product mapping mismatch.")

    if model.user_factors.shape[0] != train.shape[0]:
        raise ValueError("ALS visitor factor mapping mismatch.")

    if model.item_factors.shape[0] != train.shape[1]:
        raise ValueError("ALS item factor mapping mismatch.")

    print("Training matrix:", train.shape)
    print("Validation interactions:", validation.nnz)
    print("Content matrix:", content.shape)

    # ---------------------------------------
    # 7. PRODUCT ALIGNMENT
    # ---------------------------------------

    print("\n2. Aligning product IDs...")

    common_ids, train_cols, content_rows = np.intersect1d(
        train_item_ids,
        content_ids,
        return_indices=True
    )

    if len(common_ids) == 0:
        raise RuntimeError("No common products found.")

    aligned_train = train[:, train_cols].tocsr()

    aligned_content = content[content_rows].tocsr()

    print("Common products:", len(common_ids))

    # ---------------------------------------
    # 8. POPULARITY
    # ---------------------------------------

    print("\n3. Calculating popularity...")

    popularity = np.asarray(
        train.sum(axis=0)
    ).ravel()

    popularity_order = np.argsort(
        -popularity,
        kind="stable"
    )

    evaluation_users = np.flatnonzero(
        np.diff(validation.indptr) > 0
    )

    total_users = len(evaluation_users)

    if total_users == 0:
        raise RuntimeError("No validation visitors found.")

    print("Validation visitors:", total_users)

    # ---------------------------------------
    # 9. CACHE BASE RANKINGS
    # ---------------------------------------

    print("\n4. Generating base candidate rankings...")

    cached_rankings = []

    with threadpool_limits(limits=1, user_api="blas"):

        for start in range(0, total_users, BATCH_SIZE):

            end = min(start + BATCH_SIZE, total_users)

            batch_users = evaluation_users[start:end]

            als_item_indices, _ = model.recommend(
                batch_users,
                train[batch_users],
                N=CANDIDATE_K,
                filter_already_liked_items=True
            )

            user_profiles = (
                aligned_train[batch_users] @ aligned_content
            ).tocsr()

            content_score_matrix = (
                aligned_content @ user_profiles.T
            ).toarray()

            for batch_index, user_index in enumerate(batch_users):

                seen_items = set(
                    train.indices[
                        train.indptr[user_index]:
                        train.indptr[user_index + 1]
                    ].tolist()
                )

                # ALS candidates.
                als_ranking = [
                    int(item)
                    for item in als_item_indices[batch_index]
                    if int(item) not in seen_items
                ][:CANDIDATE_K]

                # TF-IDF candidates.
                content_scores = (
                    content_score_matrix[:, batch_index].copy()
                )

                seen_common = aligned_train[user_index].indices

                content_scores[seen_common] = -1.0

                content_positions = get_top_content_candidates(
                    content_scores,
                    CANDIDATE_K
                )

                content_ranking = [
                    int(train_cols[position])
                    for position in content_positions
                ]

                # Popularity candidates.
                popularity_ranking = get_popularity_candidates(
                    popularity_order,
                    seen_items
                )

                # Validation relevant products.
                validation_start = validation.indptr[user_index]
                validation_end = validation.indptr[user_index + 1]

                relevant = set(
                    validation.indices[
                        validation_start:validation_end
                    ].tolist()
                )

                cached_rankings.append({
                    "rankings": [
                        als_ranking,
                        content_ranking,
                        popularity_ranking
                    ],
                    "relevant": relevant
                })

            del content_score_matrix
            del user_profiles

            print(
                f"Processed {end:,} / {total_users:,} visitors"
            )

    # ---------------------------------------
    # 10. EVALUATE WEIGHT CONFIGURATIONS
    # ---------------------------------------

    print("\n5. Evaluating weight configurations...")

    all_results = []

    for config_number, weights in enumerate(
        WEIGHT_CONFIGS,
        start=1
    ):

        precision_total = 0.0
        recall_total = 0.0
        map_total = 0.0
        ndcg_total = 0.0

        hybrid_unique_products = set()
        users_without_recommendations = 0

        for cached in cached_rankings:

            recommendations = reciprocal_rank_fusion(
                cached["rankings"],
                weights
            )

            relevant = cached["relevant"]

            if not recommendations:
                users_without_recommendations += 1

            hybrid_unique_products.update(recommendations)

            precision, recall, map_score, ndcg = calculate_metrics(
                recommendations,
                relevant
            )

            precision_total += precision
            recall_total += recall
            map_total += map_score
            ndcg_total += ndcg

        results = {
            "configuration": config_number,
            "weights": weights,
            "evaluation_visitors": total_users,
            "precision_at_10": precision_total / total_users,
            "recall_at_10": recall_total / total_users,
            "map_at_10": map_total / total_users,
            "ndcg_at_10": ndcg_total / total_users,
            "unique_recommended_products": len(hybrid_unique_products),
            "catalog_coverage": (
                len(hybrid_unique_products) / train.shape[1]
            ),
            "users_without_recommendations": users_without_recommendations
        }

        all_results.append(results)

        print(
            f"Configuration {config_number}: "
            f"Precision={results['precision_at_10']:.6f}, "
            f"Recall={results['recall_at_10']:.6f}, "
            f"MAP={results['map_at_10']:.6f}, "
            f"NDCG={results['ndcg_at_10']:.6f}"
        )

    # ---------------------------------------
    # 11. SELECT BEST CONFIGURATION
    # ---------------------------------------

    # NDCG is the primary selection metric.
    # MAP is the tie-breaker.

    all_results.sort(
        key=lambda result: (
            result["ndcg_at_10"],
            result["map_at_10"]
        ),
        reverse=True
    )

    best_result = all_results[0]

    report = {
        "algorithm": "Hybrid Recommendation - Weighted RRF",
        "evaluation": "Chronological validation",
        "training_cutoff_timestamp_ms": 1438968232766,
        "k": K,
        "candidate_k": CANDIDATE_K,
        "rrf_constant": RRF_CONSTANT,
        "ranking_selection_metric": "NDCG@10, MAP@10 tie-breaker",
        "training_interactions": int(train.nnz),
        "validation_interactions": int(validation.nnz),
        "common_products": int(len(common_ids)),
        "tested_configurations": len(WEIGHT_CONFIGS),
        "best_configuration": best_result,
        "all_configurations_ranked": all_results
    }

    temporary_file = REPORT_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    temporary_file.replace(REPORT_FILE)

    # ---------------------------------------
    # 12. FINAL OUTPUT
    # ---------------------------------------

    print("\nHYBRID VALIDATION RESULTS")
    print("=" * 55)

    print("\nBEST CONFIGURATION")
    print(json.dumps(best_result, indent=4))

    print("\nALL CONFIGURATIONS RANKED")

    for result in all_results:

        print(
            f"Config {result['configuration']} | "
            f"Weights={result['weights']} | "
            f"Precision={result['precision_at_10']:.6f} | "
            f"Recall={result['recall_at_10']:.6f} | "
            f"MAP={result['map_at_10']:.6f} | "
            f"NDCG={result['ndcg_at_10']:.6f} | "
            f"Coverage={result['catalog_coverage']:.4%}"
        )

    print("\nREPORT SAVED:", REPORT_FILE)
    print("\nHYBRID VALIDATION TUNING COMPLETED")


if __name__ == "__main__":
    main()
