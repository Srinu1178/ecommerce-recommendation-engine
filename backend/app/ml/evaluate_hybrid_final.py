
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits


ARTIFACT_DIR = Path("/app/models/artifacts")

# Original 80/20 final-test artifacts
ALS_MODEL_FILE = ARTIFACT_DIR / "als_chrono_model.npz"
TRAIN_MATRIX_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_MATRIX_FILE = ARTIFACT_DIR / "als_test_matrix.npz"
TRAIN_ITEM_IDS_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

CONTENT_MATRIX_FILE = ARTIFACT_DIR / "historical_tfidf_content_product_matrix.npz"
CONTENT_IDS_FILE = ARTIFACT_DIR / "historical_content_product_ids.npy"

REPORT_FILE = ARTIFACT_DIR / "hybrid_final_test_results.json"

K = 10
CANDIDATE_K = 100
BATCH_SIZE = 4
RRF_CONSTANT = 60

# Frozen weights selected using validation data (Config 3)
ALS_WEIGHT = 0.5
CONTENT_WEIGHT = 1.0
POPULARITY_WEIGHT = 0.1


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


def reciprocal_rank_fusion(rankings):
    weights = [
        ALS_WEIGHT,
        CONTENT_WEIGHT,
        POPULARITY_WEIGHT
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

    return [item for item, score in ranked_items[:K]]


def calculate_metrics(recommendations, relevant):
    hits = [
        1 if item in relevant else 0
        for item in recommendations
    ]

    hit_count = sum(hits)
    precision = hit_count / K
    recall = hit_count / len(relevant) if relevant else 0.0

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


def main():
    print("HYBRID FINAL TEST EVALUATION")
    print("=" * 55)

    print("\nFROZEN VALIDATION WEIGHTS")
    print("ALS:", ALS_WEIGHT)
    print("TF-IDF:", CONTENT_WEIGHT)
    print("Popularity:", POPULARITY_WEIGHT)

    required_files = [
        ALS_MODEL_FILE,
        TRAIN_MATRIX_FILE,
        TEST_MATRIX_FILE,
        TRAIN_ITEM_IDS_FILE,
        CONTENT_MATRIX_FILE,
        CONTENT_IDS_FILE
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(file_path)

    print("\n1. Loading final-test artifacts...")

    train = load_npz(TRAIN_MATRIX_FILE).tocsr().astype(np.float32)
    test = load_npz(TEST_MATRIX_FILE).tocsr().astype(np.float32)

    train_item_ids = np.load(
        TRAIN_ITEM_IDS_FILE,
        allow_pickle=False
    )

    content = load_npz(CONTENT_MATRIX_FILE).tocsr().astype(np.float32)

    content_ids = np.load(
        CONTENT_IDS_FILE,
        allow_pickle=False
    )

    model = AlternatingLeastSquares.load(str(ALS_MODEL_FILE))

    if train.shape != test.shape:
        raise ValueError("Training and testing matrix shapes differ.")

    if train.shape[1] != len(train_item_ids):
        raise ValueError("ALS product mapping mismatch.")

    if content.shape[0] != len(content_ids):
        raise ValueError("Content product mapping mismatch.")

    if model.user_factors.shape[0] != train.shape[0]:
        raise ValueError("ALS visitor factor mapping mismatch.")

    if model.item_factors.shape[0] != train.shape[1]:
        raise ValueError("ALS item factor mapping mismatch.")

    print("ALS matrix:", train.shape)
    print("TF-IDF matrix:", content.shape)

    print("\n2. Aligning products...")

    common_ids, train_cols, content_rows = np.intersect1d(
        train_item_ids,
        content_ids,
        return_indices=True
    )

    if len(common_ids) == 0:
        raise ValueError("No common products found.")

    aligned_train = train[:, train_cols].tocsr()
    aligned_content = content[content_rows].tocsr()

    print("Common products:", len(common_ids))

    print("\n3. Calculating popularity...")

    popularity = np.asarray(train.sum(axis=0)).ravel()

    popularity_order = np.argsort(
        -popularity,
        kind="stable"
    )

    evaluation_users = np.flatnonzero(
        np.diff(test.indptr) > 0
    )

    print("Evaluation visitors:", len(evaluation_users))

    precision_total = 0.0
    recall_total = 0.0
    map_total = 0.0
    ndcg_total = 0.0

    als_unique_products = set()
    content_unique_products = set()
    popularity_unique_products = set()
    hybrid_unique_products = set()

    users_without_recommendations = 0

    print("\n4. Generating final-test recommendations...")

    with threadpool_limits(limits=1, user_api="blas"):

        for start in range(0, len(evaluation_users), BATCH_SIZE):

            batch_users = evaluation_users[
                start:start + BATCH_SIZE
            ]

            als_item_indices, als_scores = model.recommend(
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

                als_ranking = [
                    int(item)
                    for item in als_item_indices[batch_index]
                    if int(item) not in seen_items
                ][:CANDIDATE_K]

                content_scores = content_score_matrix[
                    :, batch_index
                ].copy()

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

                popularity_ranking = get_popularity_candidates(
                    popularity_order,
                    seen_items
                )

                als_unique_products.update(als_ranking)
                content_unique_products.update(content_ranking)
                popularity_unique_products.update(popularity_ranking)

                recommendations = reciprocal_rank_fusion([
                    als_ranking,
                    content_ranking,
                    popularity_ranking
                ])

                hybrid_unique_products.update(recommendations)

                if not recommendations:
                    users_without_recommendations += 1

                relevant = set(
                    test.indices[
                        test.indptr[user_index]:
                        test.indptr[user_index + 1]
                    ].tolist()
                )

                precision, recall, map_score, ndcg = calculate_metrics(
                    recommendations,
                    relevant
                )

                precision_total += precision
                recall_total += recall
                map_total += map_score
                ndcg_total += ndcg

            del content_score_matrix
            del user_profiles

            completed = min(
                start + BATCH_SIZE,
                len(evaluation_users)
            )

            print(
                f"Processed {completed:,} / "
                f"{len(evaluation_users):,} visitors"
            )

    total_users = len(evaluation_users)

    if total_users == 0:
        raise ValueError("No evaluation visitors found.")

    results = {
        "algorithm": "Hybrid Recommendation - Weighted RRF",
        "evaluation": "Chronological final test",
        "weights_selected_on": "Chronological validation",
        "weights_frozen": True,
        "k": K,
        "candidate_k": CANDIDATE_K,
        "rrf_constant": RRF_CONSTANT,
        "weights": {
            "als": ALS_WEIGHT,
            "tfidf_content": CONTENT_WEIGHT,
            "popularity": POPULARITY_WEIGHT
        },
        "evaluation_visitors": total_users,
        "training_interactions": int(train.nnz),
        "testing_interactions": int(test.nnz),
        "common_products": int(len(common_ids)),
        "precision_at_10": precision_total / total_users,
        "recall_at_10": recall_total / total_users,
        "map_at_10": map_total / total_users,
        "ndcg_at_10": ndcg_total / total_users,
        "unique_recommended_products": len(hybrid_unique_products),
        "catalog_coverage": (
            len(hybrid_unique_products) / train.shape[1]
        ),
        "users_without_recommendations": users_without_recommendations,
        "candidate_diversity": {
            "als_unique_products": len(als_unique_products),
            "tfidf_unique_products": len(content_unique_products),
            "popularity_unique_products": len(popularity_unique_products),
            "hybrid_unique_products": len(hybrid_unique_products)
        }
    }

    temporary_file = REPORT_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    temporary_file.replace(REPORT_FILE)

    print("\nCANDIDATE DIVERSITY DIAGNOSTICS")
    print("=" * 45)
    print("ALS unique products:", len(als_unique_products))
    print("TF-IDF unique products:", len(content_unique_products))
    print("Popularity unique products:", len(popularity_unique_products))
    print("Hybrid unique products:", len(hybrid_unique_products))

    print("\nFINAL TEST EVALUATION COMPLETED")
    print("Report:", REPORT_FILE)
    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()
