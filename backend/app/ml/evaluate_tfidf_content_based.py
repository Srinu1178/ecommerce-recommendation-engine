
from pathlib import Path
import json

import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits


# ---------------------------------------
# 1. CONFIGURATION
# ---------------------------------------

ARTIFACT_DIR = Path("/app/models/artifacts")

CONTENT_MATRIX_FILE = (
    ARTIFACT_DIR / "historical_tfidf_content_product_matrix.npz"
)
CONTENT_IDS_FILE = (
    ARTIFACT_DIR / "historical_content_product_ids.npy"
)

TRAIN_MATRIX_FILE = ARTIFACT_DIR / "als_train_matrix.npz"
TEST_MATRIX_FILE = ARTIFACT_DIR / "als_test_matrix.npz"

TRAIN_ITEM_IDS_FILE = ARTIFACT_DIR / "als_train_item_ids.npy"

REPORT_FILE = ARTIFACT_DIR / "tfidf_content_based_evaluation_results.json"

K = 10
BATCH_SIZE = 16


# ---------------------------------------
# 2. MAIN EVALUATION
# ---------------------------------------

def main():

    print("LOADING CONTENT-BASED MODEL AND DATA")

    # Load sparse matrices.
    content_matrix = load_npz(
        CONTENT_MATRIX_FILE
    ).tocsr()

    train = load_npz(
        TRAIN_MATRIX_FILE
    ).tocsr()

    test = load_npz(
        TEST_MATRIX_FILE
    ).tocsr()

    # Load original Retailrocket product IDs.
    content_item_ids = np.load(
        CONTENT_IDS_FILE,
        allow_pickle=False
    )

    train_item_ids = np.load(
        TRAIN_ITEM_IDS_FILE,
        allow_pickle=False
    )

    # ---------------------------------------
    # 3. VALIDATE INPUTS
    # ---------------------------------------

    if train.shape != test.shape:
        raise ValueError(
            "Training and testing matrix shapes differ."
        )

    if len(content_item_ids) != content_matrix.shape[0]:
        raise ValueError(
            "Content product IDs do not match matrix rows."
        )

    if len(train_item_ids) != train.shape[1]:
        raise ValueError(
            "Training item IDs do not match matrix columns."
        )

    if len(np.unique(content_item_ids)) != len(content_item_ids):
        raise ValueError("Duplicate content product IDs detected.")

    print("\nDATA SUMMARY")
    print("Content products:", len(content_item_ids))
    print("Content matrix:", content_matrix.shape)
    print("Training matrix:", train.shape)
    print("Testing matrix:", test.shape)

    # ---------------------------------------
    # 4. ALIGN PRODUCT ID MAPPINGS
    # ---------------------------------------

    # Find products present in both matrices.
    common_ids, train_cols, content_rows = np.intersect1d(
        train_item_ids,
        content_item_ids,
        return_indices=True
    )

    print("\nPRODUCT ALIGNMENT")
    print("Products in both datasets:", len(common_ids))
    print(
        "Training products without content:",
        len(train_item_ids) - len(common_ids)
    )

    if len(common_ids) == 0:
        raise RuntimeError(
            "No matching products between training and content data."
        )

    # Each selected training column now matches the corresponding
    # content matrix row.
    aligned_train = train[:, train_cols].tocsr()

    aligned_content = content_matrix[content_rows].tocsr()

    # Map original training item column -> content matrix row.
    train_to_content = np.full(
        train.shape[1],
        -1,
        dtype=np.int32
    )

    train_to_content[train_cols] = content_rows

    # ---------------------------------------
    # 5. SELECT EVALUATION USERS
    # ---------------------------------------

    evaluation_users = np.flatnonzero(
        np.diff(test.indptr) > 0
    )

    total_users = len(evaluation_users)

    print("\nEVALUATION DATA")
    print("Visitors:", total_users)
    print("Testing interactions:", test.nnz)
    print("K:", K)

    if total_users == 0:
        raise RuntimeError("No evaluation visitors found.")

    # ---------------------------------------
    # 6. METRIC COUNTERS
    # ---------------------------------------

    precision_total = 0.0
    recall_total = 0.0
    map_total = 0.0
    ndcg_total = 0.0

    recommended_products = set()

    users_without_profile = 0
    users_with_recommendations = 0

    # ---------------------------------------
    # 7. GENERATE RECOMMENDATIONS
    # ---------------------------------------

    print("\nGENERATING CONTENT-BASED RECOMMENDATIONS")

    with threadpool_limits(limits=1, user_api="blas"):

        for start in range(0, total_users, BATCH_SIZE):

            end = min(start + BATCH_SIZE, total_users)

            batch_users = evaluation_users[start:end]

            # Build visitor profiles:
            # Historical interaction confidence x product features.
            user_profiles = (
                train[batch_users][:, train_cols]
                @ aligned_content
            ).tocsr()

            # Similarity scores:
            # Product vectors x visitor profiles.
            score_matrix = (
                content_matrix @ user_profiles.T
            ).toarray()

            for batch_index, user_id in enumerate(batch_users):

                scores = score_matrix[:, batch_index]

                # Products already interacted with during training.
                seen_train_indices = train.indices[
                    train.indptr[user_id]:
                    train.indptr[user_id + 1]
                ]

                seen_content_indices = train_to_content[
                    seen_train_indices
                ]

                seen_content_indices = seen_content_indices[
                    seen_content_indices >= 0
                ]

                # Exclude previously seen products.
                scores[seen_content_indices] = -1.0

                # Only recommend products with positive similarity.
                candidate_indices = np.flatnonzero(
                    scores > 0
                )

                if len(candidate_indices) == 0:
                    users_without_profile += 1
                    recommendations = []

                else:
                    n = min(K, len(candidate_indices))

                    candidate_scores = scores[candidate_indices]

                    selected = np.argpartition(
                        candidate_scores,
                        -n
                    )[-n:]

                    selected = selected[
                        np.argsort(
                            candidate_scores[selected]
                        )[::-1]
                    ]

                    recommendations = candidate_indices[selected].tolist()

                if recommendations:
                    users_with_recommendations += 1

                # ---------------------------------------
                # 8. FIND RELEVANT TEST PRODUCTS
                # ---------------------------------------

                test_start = test.indptr[user_id]
                test_end = test.indptr[user_id + 1]

                relevant_train_indices = test.indices[
                    test_start:test_end
                ]

                # Convert relevant training item indices to
                # historical content matrix row indices.
                relevant_content_indices = train_to_content[
                    relevant_train_indices
                ]

                relevant = set(
                    relevant_content_indices[
                        relevant_content_indices >= 0
                    ].tolist()
                )

                # IMPORTANT:
                # Recall denominator includes all test products,
                # even those without historical content features.
                relevant_count = len(relevant_train_indices)

                hits = 0
                precision_sum = 0.0
                dcg = 0.0

                for rank, item_index in enumerate(
                    recommendations,
                    start=1
                ):

                    recommended_products.add(int(item_index))

                    if item_index in relevant:
                        hits += 1

                        precision_sum += hits / rank

                        dcg += 1.0 / np.log2(rank + 1)

                # Same metric definitions as ALS evaluation.
                precision_total += hits / K

                recall_total += hits / relevant_count

                map_total += (
                    precision_sum / min(K, relevant_count)
                )

                ideal_hits = min(K, relevant_count)

                ideal_dcg = sum(
                    1.0 / np.log2(rank + 1)
                    for rank in range(1, ideal_hits + 1)
                )

                ndcg_total += (
                    dcg / ideal_dcg if ideal_dcg else 0.0
                )

            completed = end

            print(
                f"Evaluated {completed:,} / {total_users:,} visitors"
            )

            del score_matrix
            del user_profiles

    # ---------------------------------------
    # 9. CALCULATE FINAL METRICS
    # ---------------------------------------

    precision = precision_total / total_users
    recall = recall_total / total_users
    map_score = map_total / total_users
    ndcg = ndcg_total / total_users

    coverage = (
        len(recommended_products) / len(content_item_ids)
    )

    # ---------------------------------------
    # 10. SAVE REPORT
    # ---------------------------------------

    results = {
        "algorithm": "TF-IDF Content-Based Filtering",
        "evaluation": "Chronological holdout",
        "k": K,
        "evaluation_visitors": total_users,
        "training_interactions": int(train.nnz),
        "testing_interactions": int(test.nnz),
        "products_with_content": int(len(content_item_ids)),
        "products_shared_with_als": int(len(common_ids)),
        "users_without_recommendations": users_without_profile,
        "users_with_recommendations": users_with_recommendations,
        "precision_at_10": precision,
        "recall_at_10": recall,
        "map_at_10": map_score,
        "ndcg_at_10": ndcg,
        "unique_recommended_products": len(recommended_products),
        "catalog_coverage": coverage
    }

    REPORT_FILE.write_text(
        json.dumps(results, indent=4)
    )

    # ---------------------------------------
    # 11. DISPLAY RESULTS
    # ---------------------------------------

    print("\nCONTENT-BASED EVALUATION RESULTS")
    print("=" * 45)

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nREPORT SAVED:", REPORT_FILE)

    print("\nCONTENT-BASED EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
